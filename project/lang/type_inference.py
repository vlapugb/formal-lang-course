"""Static checks and name resolution for graph query programs."""

from collections import defaultdict

from project.lang.antlr.GraphQueryParser import GraphQueryParser
from project.lang.antlr.GraphQueryVisitor import GraphQueryVisitor

VERTICES = "Set<int>"
PAIRS = "Set<int * int>"
LANGUAGES = ("char", "FA", "RSM")


def _error(token, message: str) -> TypeError:
    return TypeError(f"line {token.line}:{token.column + 1} {message}")


def bounds(ctx: GraphQueryParser.MyrangeContext) -> tuple[int, int | None]:
    lower = int(ctx.lower.text)
    if not ctx.dots:
        return lower, lower
    upper = int(ctx.upper.text) if ctx.upper else None
    if upper is not None and upper < lower:
        raise _error(ctx.start, f"invalid repetition range {ctx.getText()}")
    return lower, upper


class TypeChecker(GraphQueryVisitor):
    """Resolve references to individual bindings, including recursive rules."""

    def __init__(self, tree: GraphQueryParser.ProgContext):
        self.definitions = defaultdict(list)
        self.types = {}
        self.references = {}
        self.intersections = {}
        for stmt in tree.stmt():
            binding = stmt.bind() or stmt.declare()
            if binding:
                self.definitions[binding.VAR().getText()].append(binding)
        self.visit(tree)

    def _lookup(self, token, *, forward=False):
        definitions = self.definitions[token.text]
        for binding in reversed(definitions):
            if binding.stop.tokenIndex < token.tokenIndex:
                return binding
        # Grammar productions can be given in any order.
        if forward and definitions:
            first = definitions[0]
            if isinstance(first, GraphQueryParser.BindContext):
                expr = first.expr()
                if expr.regexp() or expr.CHAR() or expr.VAR():
                    return first
        raise _error(token, f"undefined variable '{token.text}'")

    def _expect(self, ctx, *expected):
        actual = self.visit(ctx)
        if actual not in expected:
            raise _error(ctx.start, f"expected {' or '.join(expected)}, got {actual}")
        return actual

    def _graph(self, token):
        if self.visit(self._lookup(token)) != "graph":
            raise _error(token, f"'{token.text}' is not a graph")

    def _reference(self, ctx, *, pattern=False):
        alias = isinstance(ctx.parentCtx, GraphQueryParser.BindContext)
        binding = self._lookup(ctx.start, forward=pattern or alias)
        kind = self.visit(binding)
        if kind in LANGUAGES:
            self.references[ctx] = binding.expr()
        elif pattern or binding.stop.tokenIndex >= ctx.start.tokenIndex:
            raise _error(
                ctx.start, f"expected a language for '{ctx.start.text}', got {kind}"
            )
        return kind

    def visitDeclare(self, ctx):
        return "graph"

    def visitBind(self, ctx):
        if ctx not in self.types:
            # Only grammar productions and their aliases can be recursive.
            recursive = ctx.expr().regexp() or ctx.expr().VAR()
            self.types[ctx] = "RSM" if recursive else None
            self.types[ctx] = self.visit(ctx.expr())
        if self.types[ctx] is None:
            raise _error(ctx.start, f"cyclic definition of '{ctx.VAR().getText()}'")
        return self.types[ctx]

    def visitAdd(self, ctx):
        self._graph(ctx.VAR().symbol)
        expected = {"vertex": "int", "edge": "edge", "vertices": VERTICES}
        self._expect(ctx.expr(), expected[ctx.kind.text])

    visitRemove = visitAdd

    def visitExpr(self, ctx):
        if ctx.NUM():
            return "int"
        if ctx.CHAR():
            return "char"
        if ctx.VAR():
            pattern = isinstance(ctx.parentCtx, GraphQueryParser.SelectContext)
            return self._reference(ctx, pattern=pattern)
        return self.visitChildren(ctx)

    def visitSet_expr(self, ctx):
        for item in ctx.expr():
            self._expect(item, "int")
        return VERTICES

    def visitEdge_expr(self, ctx):
        for item, kind in zip(ctx.expr(), ("int", "char", "int")):
            self._expect(item, kind)
        return "edge"

    def visitRegexp(self, ctx):
        if ctx.CHAR():
            return "FA"
        if ctx.VAR():
            kind = self._reference(ctx, pattern=True)
            return "FA" if kind == "char" else kind

        operands = ctx.regexp()
        kinds = [self.visit(operand) for operand in operands]
        if ctx.myrange():
            bounds(ctx.myrange())
        if ctx.op and ctx.op.text == "&":
            if kinds == ["RSM", "RSM"]:
                raise _error(ctx.op, "cannot intersect two context-free languages")
            if kinds[1] == "RSM":
                operands.reverse()
            self.intersections[ctx] = tuple(operands)
        return "RSM" if "RSM" in kinds else "FA"

    def visitSelect(self, ctx):
        self._graph(ctx.graph)
        endpoints = {ctx.source.text, ctx.target.text}
        for token in ctx.result:
            if token.text not in endpoints:
                raise _error(token, f"unknown return variable '{token.text}'")
        for restriction in ctx.v_filter():
            name = restriction.VAR().getText()
            if name not in endpoints:
                raise _error(restriction.start, f"unknown filter variable '{name}'")
            self._expect(restriction.expr(), VERTICES)
        self._expect(ctx.expr(), *LANGUAGES)
        return VERTICES if len(ctx.result) == 1 else PAIRS


def infer_types(tree: GraphQueryParser.ProgContext) -> dict[str, str]:
    """Return the final type of each name, raising TypeError on the first error."""
    checker = TypeChecker(tree)
    return {
        name: checker.visit(bindings[-1])
        for name, bindings in checker.definitions.items()
    }
