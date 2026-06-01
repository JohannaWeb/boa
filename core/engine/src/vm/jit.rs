//! Cranelift-backed native compilation for small bytecode fragments.

use std::{fmt, mem};

use cranelift_codegen::ir::{AbiParam, InstBuilder, types};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module, default_libcall_names};

use super::{
    CodeBlock,
    opcode::{Instruction, InstructionIterator, RegisterOperand},
};

type NativeFn = unsafe extern "C" fn() -> f64;

pub(crate) struct CompiledFunction {
    entry: NativeFn,
    _module: JITModule,
}

impl fmt::Debug for CompiledFunction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompiledFunction")
            .field("entry", &(self.entry as *const ()))
            .finish_non_exhaustive()
    }
}

impl CompiledFunction {
    /// Calls the compiled function.
    ///
    /// # Safety
    ///
    /// The function pointer is created by Cranelift with the exact ABI used by
    /// [`NativeFn`], and the owning module is kept alive by `self`.
    pub(crate) unsafe fn call(&self) -> f64 {
        // SAFETY: See the method-level safety contract.
        unsafe { (self.entry)() }
    }
}

/// Try to compile a code block to native code.
pub(crate) fn compile(code_block: &CodeBlock) -> Option<CompiledFunction> {
    if !is_candidate(code_block) {
        return None;
    }

    compile_inner(code_block).ok()
}

fn is_candidate(code_block: &CodeBlock) -> bool {
    code_block.handlers.is_empty()
        && code_block.constants.is_empty()
        && !code_block.is_async()
        && !code_block.is_generator()
        && !code_block.is_class_constructor()
}

fn compile_inner(code_block: &CodeBlock) -> Result<CompiledFunction, String> {
    let builder = JITBuilder::new(default_libcall_names()).map_err(|err| err.to_string())?;
    let mut module = JITModule::new(builder);
    let mut ctx = module.make_context();

    ctx.func.signature.returns.push(AbiParam::new(types::F64));

    let func_id = module
        .declare_function(
            &format!("boa_jit_{}", code_block.debug_id),
            Linkage::Local,
            &ctx.func.signature,
        )
        .map_err(|err| err.to_string())?;

    let mut function_builder_context = FunctionBuilderContext::new();
    {
        let mut builder = FunctionBuilder::new(&mut ctx.func, &mut function_builder_context);
        let block = builder.create_block();
        builder.switch_to_block(block);
        builder.seal_block(block);

        let mut compiler = NumericCompiler::new(code_block.register_count as usize);
        compiler.compile(code_block, &mut builder)?;

        builder.finalize();
    }

    module
        .define_function(func_id, &mut ctx)
        .map_err(|err| err.to_string())?;
    module.clear_context(&mut ctx);
    module
        .finalize_definitions()
        .map_err(|err| err.to_string())?;

    let entry = module.get_finalized_function(func_id);
    // SAFETY: Cranelift emitted a function with the `NativeFn` signature above.
    let entry = unsafe { mem::transmute::<*const u8, NativeFn>(entry) };

    Ok(CompiledFunction {
        entry,
        _module: module,
    })
}

struct NumericCompiler {
    registers: Vec<Option<cranelift_codegen::ir::Value>>,
    accumulator: Option<cranelift_codegen::ir::Value>,
}

impl NumericCompiler {
    fn new(register_count: usize) -> Self {
        Self {
            registers: vec![None; register_count],
            accumulator: None,
        }
    }

    fn compile(
        &mut self,
        code_block: &CodeBlock,
        builder: &mut FunctionBuilder<'_>,
    ) -> Result<(), String> {
        for (_, _, instruction) in InstructionIterator::new(&code_block.bytecode) {
            match instruction {
                Instruction::StoreZero { dst } => self.store_number(dst, 0.0, builder),
                Instruction::StoreOne { dst } => self.store_number(dst, 1.0, builder),
                Instruction::StoreInt8 { dst, value } => {
                    self.store_number(dst, f64::from(value), builder);
                }
                Instruction::StoreInt16 { dst, value } => {
                    self.store_number(dst, f64::from(value), builder);
                }
                Instruction::StoreInt32 { dst, value } => {
                    self.store_number(dst, f64::from(value), builder);
                }
                Instruction::StoreFloat { dst, value } => {
                    self.store_number(dst, f64::from(value), builder);
                }
                Instruction::StoreDouble { dst, value } => self.store_number(dst, value, builder),
                Instruction::StoreNan { dst } => self.store_number(dst, f64::NAN, builder),
                Instruction::StorePositiveInfinity { dst } => {
                    self.store_number(dst, f64::INFINITY, builder);
                }
                Instruction::StoreNegativeInfinity { dst } => {
                    self.store_number(dst, f64::NEG_INFINITY, builder);
                }
                Instruction::Move { dst, src } => {
                    let value = self.load(src)?;
                    self.store(dst, value)?;
                }
                Instruction::Add { dst, lhs, rhs } => {
                    self.binary(dst, lhs, rhs, builder, BinaryOp::Add)?;
                }
                Instruction::Sub { dst, lhs, rhs } => {
                    self.binary(dst, lhs, rhs, builder, BinaryOp::Sub)?;
                }
                Instruction::Mul { dst, lhs, rhs } => {
                    self.binary(dst, lhs, rhs, builder, BinaryOp::Mul)?;
                }
                Instruction::Div { dst, lhs, rhs } => {
                    self.binary(dst, lhs, rhs, builder, BinaryOp::Div)?;
                }
                Instruction::SetAccumulator { src } => {
                    self.accumulator = Some(self.load(src)?);
                }
                Instruction::CheckReturn => {}
                Instruction::Return => {
                    let value = self
                        .accumulator
                        .ok_or_else(|| "return without numeric accumulator".to_owned())?;
                    builder.ins().return_(&[value]);
                    return Ok(());
                }
                _ => return Err("unsupported bytecode for Cranelift JIT".to_owned()),
            }
        }

        Err("code block does not end in Return".to_owned())
    }

    fn store_number(
        &mut self,
        dst: RegisterOperand,
        value: f64,
        builder: &mut FunctionBuilder<'_>,
    ) {
        let value = builder.ins().f64const(value);
        self.store(dst, value)
            .expect("register index must be in range for compiled bytecode");
    }

    fn binary(
        &mut self,
        dst: RegisterOperand,
        lhs: RegisterOperand,
        rhs: RegisterOperand,
        builder: &mut FunctionBuilder<'_>,
        op: BinaryOp,
    ) -> Result<(), String> {
        let lhs = self.load(lhs)?;
        let rhs = self.load(rhs)?;
        let value = match op {
            BinaryOp::Add => builder.ins().fadd(lhs, rhs),
            BinaryOp::Sub => builder.ins().fsub(lhs, rhs),
            BinaryOp::Mul => builder.ins().fmul(lhs, rhs),
            BinaryOp::Div => builder.ins().fdiv(lhs, rhs),
        };
        self.store(dst, value)
    }

    fn load(&self, register: RegisterOperand) -> Result<cranelift_codegen::ir::Value, String> {
        self.registers
            .get(usize::from(register))
            .and_then(|value| *value)
            .ok_or_else(|| "read from non-numeric register".to_owned())
    }

    fn store(
        &mut self,
        register: RegisterOperand,
        value: cranelift_codegen::ir::Value,
    ) -> Result<(), String> {
        let register = usize::from(register);
        let Some(slot) = self.registers.get_mut(register) else {
            return Err("register index out of bounds".to_owned());
        };
        *slot = Some(value);
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
}

#[cfg(test)]
mod tests {
    use boa_string::JsString;

    use super::*;
    use crate::vm::opcode::BytecodeEmitter;

    #[test]
    fn compiles_numeric_arithmetic() {
        let mut bytecode = BytecodeEmitter::new();
        let lhs = RegisterOperand::new(0);
        let rhs = RegisterOperand::new(1);
        let dst = RegisterOperand::new(2);

        bytecode.emit_store_double(lhs, 3.0);
        bytecode.emit_store_double(rhs, 4.0);
        bytecode.emit_add(dst, lhs, rhs);
        bytecode.emit_set_accumulator(dst);
        bytecode.emit_return();

        let mut code_block = CodeBlock::new(JsString::default(), 0, true);
        code_block.register_count = 3;
        code_block.bytecode = bytecode.into_bytecode();

        let compiled = compile(&code_block).expect("numeric bytecode should compile");

        // SAFETY: The JIT compiler creates a zero-argument function returning f64.
        let result = unsafe { compiled.call() };
        assert_eq!(result, 7.0);
    }
}
