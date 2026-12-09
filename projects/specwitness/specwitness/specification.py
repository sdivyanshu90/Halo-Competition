"""A bounded, side-effect-free subset of Python for display and interpretation."""

import ast
import itertools
import operator
from dataclasses import dataclass

Scalar = int | bool | str
Inputs = dict[str, Scalar]

ARITHMETIC = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}
COMPARISONS = {
    ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt,
    ast.GtE: operator.ge, ast.Eq: operator.eq, ast.NotEq: operator.ne,
}


def same(left: Scalar, right: Scalar) -> bool:
    return type(left) is type(right) and left == right


def require(value, kind):
    if type(value) is not kind:
        raise ValueError(f"expected {kind.__name__}")
    return value


@dataclass(frozen=True)
class Field:
    name: str
    values: tuple[Scalar, ...]

    def public(self):
        if type(self.values[0]) is int:
            return {"name": self.name, "type": "integer", "min": min(self.values),
                    "max": max(self.values)}
        return {"name": self.name, "type": type(self.values[0]).__name__,
                "choices": list(self.values)}


@dataclass(frozen=True)
class Domain:
    fields: tuple[Field, ...]

    def contains(self, inputs):
        return (
            type(inputs) is dict
            and inputs.keys() == {field.name for field in self.fields}
            and all(any(same(inputs[field.name], value) for value in field.values)
                    for field in self.fields)
        )

    def __iter__(self):
        names = [field.name for field in self.fields]
        for values in itertools.product(*(field.values for field in self.fields)):
            yield dict(zip(names, values))

    def key(self, inputs):
        return tuple(inputs[field.name] for field in self.fields)


@dataclass(frozen=True)
class Program:
    fields: tuple[str, ...]
    expression: ast.expr

    @classmethod
    def parse(cls, source, fields):
        if len(source) > 2048:
            raise ValueError("program exceeds source limit")
        module = ast.parse(source)
        match module.body:
            case [ast.FunctionDef(name="run", args=args, body=[ast.Return(value=expression)],
                                  decorator_list=[], returns=None, type_params=[])]:
                if (tuple(arg.arg for arg in args.args) != fields
                        or any(arg.annotation for arg in args.args)
                        or args.posonlyargs or args.kwonlyargs or args.vararg
                        or args.kwarg or args.defaults):
                    raise ValueError("program signature differs from domain")
            case _:
                raise ValueError("program must be a single run function with one return")
        if expression is None:
            raise ValueError("return requires an expression")
        if sum(1 for _ in ast.walk(expression)) > 120:
            raise ValueError("program exceeds expression limit")
        check(expression, fields)
        return cls(fields, expression)

    def __call__(self, inputs):
        return interpret(self.expression, inputs)

    def signature(self, abstract_constants=False):
        expression = ast.parse(ast.unparse(self.expression), mode="eval")
        for node in ast.walk(expression):
            if isinstance(node, ast.Name):
                node.id = f"arg{self.fields.index(node.id)}"
            elif abstract_constants and isinstance(node, ast.Constant):
                node.value = type(node.value).__name__
        return ast.dump(expression, include_attributes=False)


def check(node, fields):
    match node:
        case ast.Name(id=name) if name in fields:
            return
        case ast.Constant(value=value) if type(value) in (bool, int, str):
            if type(value) is int and abs(value) > 100_000:
                raise ValueError("integer literal exceeds limit")
        case ast.IfExp(test=test, body=body, orelse=other):
            for child in (test, body, other):
                check(child, fields)
        case ast.UnaryOp(op=ast.Not(), operand=operand):
            check(operand, fields)
        case ast.BoolOp(op=ast.And() | ast.Or(), values=values):
            for child in values:
                check(child, fields)
        case ast.BinOp(left=left, op=op, right=right) if type(op) in ARITHMETIC:
            check(left, fields)
            check(right, fields)
        case ast.Compare(left=left, ops=[op], comparators=[right]) if type(op) in COMPARISONS:
            check(left, fields)
            check(right, fields)
        case _:
            raise ValueError(f"unsupported expression: {type(node).__name__}")


def interpret(node, inputs):
    match node:
        case ast.Name(id=name):
            return inputs[name]
        case ast.Constant(value=value):
            return value
        case ast.IfExp(test=test, body=body, orelse=other):
            branch = body if require(interpret(test, inputs), bool) else other
            return interpret(branch, inputs)
        case ast.UnaryOp(operand=operand):
            return not require(interpret(operand, inputs), bool)
        case ast.BoolOp(op=ast.And(), values=values):
            return all(require(interpret(child, inputs), bool) for child in values)
        case ast.BoolOp(values=values):
            return any(require(interpret(child, inputs), bool) for child in values)
        case ast.BinOp(left=left, op=op, right=right):
            value = ARITHMETIC[type(op)](require(interpret(left, inputs), int),
                                         require(interpret(right, inputs), int))
            if abs(value) > 1_000_000_000:
                raise ValueError("integer result exceeds limit")
            return value
        case ast.Compare(left=left, ops=[op], comparators=[right]):
            lhs, rhs = interpret(left, inputs), interpret(right, inputs)
            if isinstance(op, ast.Eq):
                return same(lhs, rhs)
            if isinstance(op, ast.NotEq):
                return not same(lhs, rhs)
            return COMPARISONS[type(op)](require(lhs, int), require(rhs, int))
    raise AssertionError("unvalidated expression")


def render(fields, expression):
    return f"def run({', '.join(fields)}):\n    return {expression}\n"


def refactor(expression):
    conditional = ast.parse(expression, mode="eval").body
    return (f"({ast.unparse(conditional.orelse)}) if not ({ast.unparse(conditional.test)}) "
            f"else ({ast.unparse(conditional.body)})")
