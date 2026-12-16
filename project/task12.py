"""Type checking and execution of graph query programs.

ANTLR visitors resolve names and check types before any graph is modified.
Both regular and recursive patterns compile to context-free grammars, so the
sparse matrix algorithm from task 7 handles both and preserves empty paths.
For intersections, a finite automaton checks that the same word matches both
operands, even when parallel edges connect the same pair of vertices.
"""

from networkx import MultiDiGraph

from project.lang.antlr.GraphQueryParser import GraphQueryParser
from project.lang.antlr.GraphQueryVisitor import GraphQueryVisitor
from project.lang.query_grammar import QueryGrammar
from project.lang.type_inference import LANGUAGES, TypeChecker, infer_types
from project.matrix_cfpq import matrix_based_cfpq
from project.task11 import program_to_tree

QueryResult = set[int] | set[tuple[int, int]]


class _Interpreter(GraphQueryVisitor):
    def __init__(self, checker: TypeChecker):
        self.checker = checker
        self.values = {}
        self.results = {}

    def visitDeclare(self, ctx):
        self.values[ctx.VAR().getText()] = MultiDiGraph()

    def visitBind(self, ctx):
        # Language references were resolved statically and are compiled on demand.
        if self.checker.types[ctx] in LANGUAGES:
            return
        name = ctx.VAR().getText()
        value = self.visit(ctx.expr())
        self.values[name] = value
        if ctx.expr().select():
            self.results[name] = value

    def visitExpr(self, ctx):
        if ctx.NUM():
            return int(ctx.NUM().getText())
        if ctx.CHAR():
            return ctx.CHAR().getText()[1]
        if ctx.VAR():
            if ctx in self.checker.references:
                return self.visit(self.checker.references[ctx])
            return self.values[ctx.VAR().getText()]
        return self.visitChildren(ctx)

    def visitSet_expr(self, ctx):
        return {self.visit(item) for item in ctx.expr()}

    def visitEdge_expr(self, ctx):
        return tuple(self.visit(item) for item in ctx.expr())

    def visitAdd(self, ctx):
        graph = self.values[ctx.VAR().getText()]
        value = self.visit(ctx.expr())
        if ctx.kind.text == "edge":
            source, label, target = value
            graph.add_edge(source, target, key=label, label=label)
        else:
            graph.add_node(value)

    def visitRemove(self, ctx):
        graph = self.values[ctx.VAR().getText()]
        value = self.visit(ctx.expr())
        if ctx.kind.text == "edge":
            source, label, target = value
            graph.remove_edges_from([(source, target, label)])
        else:
            graph.remove_nodes_from([value] if ctx.kind.text == "vertex" else value)

    def visitSelect(self, ctx):
        graph = self.values[ctx.graph.text]
        source, target = ctx.source.text, ctx.target.text
        filters = {}
        for restriction in ctx.v_filter():
            name = restriction.VAR().getText()
            vertices = self.visit(restriction.expr())
            filters[name] = filters[name] & vertices if name in filters else vertices

        starts = filters.get(source, graph.nodes)
        finals = filters.get(target, graph.nodes)
        # The matrix API treats empty filters as unrestricted.
        if not starts or not finals:
            return set()
        # Explicit domains may include isolated vertices missing from the edge list.
        missing = (starts | finals) - graph.nodes
        if missing:
            graph = graph.copy()
            graph.add_nodes_from(missing)

        grammar = QueryGrammar(self.checker).build(ctx.expr())
        pairs = matrix_based_cfpq(grammar, graph, starts, finals)
        if source == target:
            pairs = {(s, t) for s, t in pairs if s == t}
        if len(ctx.result) == 2 and ctx.result[0].text != ctx.result[1].text:
            return pairs
        index = 0 if ctx.result[0].text == source else 1
        if len(ctx.result) == 1:
            return {pair[index] for pair in pairs}
        return {(pair[index], pair[index]) for pair in pairs}


def typing_program(program: str) -> bool:
    """Check syntax and types without executing any statements."""
    tree, valid = program_to_tree(program)
    if not valid:
        return False
    try:
        infer_types(tree)
    except TypeError:
        return False
    return True


def exec_tree(tree: GraphQueryParser.ProgContext) -> dict[str, QueryResult]:
    """Check a parsed program before executing it in a fresh environment."""
    interpreter = _Interpreter(TypeChecker(tree))
    interpreter.visit(tree)
    return interpreter.results


def exec_program(program: str) -> dict[str, QueryResult]:
    """Return all named select results or raise SyntaxError or TypeError."""
    tree, _ = program_to_tree(program, strict=True)
    return exec_tree(tree)
