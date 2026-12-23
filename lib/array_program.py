"""逐元素解释数值型 Python 函数。可调用的函数和输入完全由评测任务提供。"""

import ast
import math
import operator
from functools import reduce

import numpy as np


class ProgramError(ValueError):
    """候选代码无法运行或没有产生有效预测。"""


_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: np.divide}
_COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
            ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}


def run_array_program(source, name, signature, inputs, primitives):
    if not isinstance(source, str) or len(source) > 6000:
        raise ProgramError("源码必须是至多 6000 字符的字符串")
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ProgramError(f"语法错误：{exc}") from exc
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ProgramError("请提交一个函数定义")
    fn = tree.body[0]
    args = fn.args
    if (fn.name != name or [a.arg for a in args.args] != list(signature)
            or args.vararg or args.kwarg or args.kwonlyargs or args.posonlyargs or args.defaults
            or fn.decorator_list or fn.returns or any(a.annotation for a in args.args)
            or getattr(fn, "type_params", []) or sum(1 for _ in ast.walk(tree)) > 650):
        raise ProgramError("函数签名不符，或程序超过 650 个语法节点")
    values = dict(inputs)
    functions = {"abs": np.abs, "min": lambda *xs: reduce(np.minimum, xs),
                 "max": lambda *xs: reduce(np.maximum, xs), **primitives}

    def value(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if abs(node.value) <= 1_000_000 and math.isfinite(node.value):
                return float(node.value)
        if isinstance(node, ast.Name) and node.id in values:
            return values[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            return _BINARY[type(node.op)](value(node.left), value(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd, ast.Not)):
            op = {ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Not: np.logical_not}
            return op[type(node.op)](value(node.operand))
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARE:
            return _COMPARE[type(node.ops[0])](value(node.left), value(node.comparators[0]))
        if isinstance(node, ast.BoolOp):
            op = np.logical_and if isinstance(node.op, ast.And) else np.logical_or
            return reduce(op, (value(item) for item in node.values))
        if isinstance(node, ast.IfExp):
            return np.where(value(node.test), value(node.body), value(node.orelse))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            func = node.func.id
            if func in functions and 1 <= len(node.args) <= 12:
                if func not in ("min", "max") and len(node.args) != 1:
                    raise ProgramError(f"{func} 只接受一个参数")
                if func in primitives:
                    arg = node.args[0]
                    if not isinstance(arg, ast.Constant) or type(arg.value) is not int:
                        raise ProgramError(f"{func} 的时间间隔必须为整数字面量")
                    return functions[func](arg.value)
                return functions[func](*(value(arg) for arg in node.args))
        raise ProgramError(f"不支持的表达式：{ast.unparse(node)[:100]}")

    if not isinstance(fn.body[-1], ast.Return) or fn.body[-1].value is None:
        raise ProgramError("最后一行必须返回一个数值")
    with np.errstate(all="ignore"):
        for stmt in fn.body[:-1]:
            if (not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1
                    or not isinstance(stmt.targets[0], ast.Name)):
                raise ProgramError("函数体支持局部赋值和最后一行 return，分支使用条件表达式")
            target = stmt.targets[0].id
            if target in signature or target in functions:
                raise ProgramError(f"不能覆盖输入或函数 {target}")
            values[target] = value(stmt.value)
        return value(fn.body[-1].value)
