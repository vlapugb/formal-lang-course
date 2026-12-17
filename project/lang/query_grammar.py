"""Translate a checked path expression into a grammar for matrix CFPQ."""

from collections import defaultdict
from itertools import product

from pyformlang.cfg import CFG, Production, Terminal, Variable
from pyformlang.regular_expression import Regex

from project.lang.antlr.GraphQueryVisitor import GraphQueryVisitor
from project.lang.type_inference import TypeChecker, bounds


def _power(expr: Regex, count: int) -> Regex:
    # A left-deep concatenation can exhaust the stack during NFA construction.
    result = Regex("$")
    while count:
        if count % 2:
            result = result.concatenate(expr)
        expr = expr.concatenate(expr)
        count //= 2
    return result


class _Regular(GraphQueryVisitor):
    """Build the regular operand of an intersection."""

    def __init__(self, checker):
        self.references = checker.references

    def visitExpr(self, ctx):
        if ctx.CHAR():
            return Regex(ctx.CHAR().getText()[1])
        if ctx.VAR():
            return self.visit(self.references[ctx])
        return self.visitChildren(ctx)

    def visitRegexp(self, ctx):
        if ctx.CHAR() or ctx.VAR():
            return self.visitExpr(ctx)
        left = self.visit(ctx.regexp(0))
        if not ctx.op:
            return left
        if ctx.myrange():
            low, high = bounds(ctx.myrange())
            result = _power(left, low)
            if high is None:
                return result.concatenate(left.kleene_star())
            return result.concatenate(_power(left.union(Regex("$")), high - low))
        right = self.visit(ctx.regexp(1))
        if ctx.op.text == ".":
            return left.concatenate(right)
        if ctx.op.text == "|":
            return left.union(right)
        intersection = left.to_epsilon_nfa().get_intersection(right.to_epsilon_nfa())
        return intersection.to_deterministic().minimize().to_regex()


class QueryGrammar(GraphQueryVisitor):
    """Use parse nodes as nonterminals, sharing rules across references."""

    def __init__(self, checker: TypeChecker):
        self.checker = checker
        self.rules = {}
        self.guards = {}

    def visit(self, ctx):
        # Record the symbol before following a potentially recursive reference.
        head = Variable(ctx)
        if head not in self.rules:
            self.rules[head] = []
            self.rules[head] = super().visit(ctx)
        return head

    def visitExpr(self, ctx):
        if ctx.CHAR():
            return [(Terminal(ctx.CHAR().getText()[1]),)]
        if ctx.VAR():
            return [(self.visit(self.checker.references[ctx]),)]
        return [(self.visit(ctx.regexp()),)]

    def visitRegexp(self, ctx):
        if ctx.CHAR() or ctx.VAR():
            return self.visitExpr(ctx)
        if ctx in self.checker.intersections:
            body, regular = self.checker.intersections[ctx]
            regex = _Regular(self.checker).visit(regular)
            self.guards[Variable(ctx)] = (
                regex.to_epsilon_nfa().to_deterministic().minimize()
            )
            return [(self.visit(body),)]
        left = self.visit(ctx.regexp(0))
        if not ctx.op:
            return [(left,)]
        if ctx.myrange():
            return [(self._repeat(left, *bounds(ctx.myrange())),)]
        right = self.visit(ctx.regexp(1))
        if ctx.op.text == "|":
            return [(left,), (right,)]
        return [(left, right)]

    def _repeat(self, item, low, high):
        # Split intervals in halves to share powers even for large bounds.
        head = Variable((item, low, high))
        if head in self.rules:
            return head
        if high == 0:
            bodies = [()]
        elif high == 1:
            bodies = [(item,)] if low else [(), (item,)]
        elif high is None:
            if low:
                bodies = [(self._repeat(item, low, low), self._repeat(item, 0, None))]
            else:
                bodies = [(), (item, head)]
        else:
            left = self._repeat(item, low // 2, high // 2)
            right = self._repeat(item, low - low // 2, high - high // 2)
            bodies = [(left, right)]
        self.rules[head] = bodies
        return head

    def build(self, expr) -> CFG:
        start = self.visit(expr)
        if self.guards:
            return self._intersect(start)
        return CFG(
            start_symbol=start,
            productions=[
                Production(head, body)
                for head, bodies in self.rules.items()
                for body in bodies
            ],
        )

    def _intersect(self, start):
        """Refine nonterminals by the action of a word on all guard DFAs."""
        # State 0 is a shared sink for missing transitions.
        indices = {}
        for head, dfa in self.guards.items():
            for state in dfa.states:
                indices[head, state] = len(indices) + 1
        identity = tuple(range(len(indices) + 1))
        transitions = defaultdict(lambda: [0] * len(identity))
        accepting = {}
        for head, dfa in self.guards.items():
            accepting[head] = (
                indices[head, dfa.start_state],
                {indices[head, end] for end in dfa.final_states},
            )
            for state, edges in dfa.to_dict().items():
                for label, target in edges.items():
                    transitions[label.value][indices[head, state]] = indices[
                        head, target
                    ]

        variants = defaultdict(dict)

        def derive(body):
            if not body:
                yield identity, []
            elif isinstance(body[0], Terminal):
                yield tuple(transitions[body[0].value]), body
            elif len(body) == 1:
                for action, child in list(variants[body[0]].items()):
                    yield action, [child]
            else:
                left, right = (variants[child].items() for child in body)
                for (first, x), (second, y) in product(left, right):
                    yield tuple(second[i] for i in first), [x, y]

        # A finite set of actions suffices even for recursive intersections.
        productions = set()
        changed = True
        while changed:
            changed = False
            for head, bodies in self.rules.items():
                for body in bodies:
                    for action, children in derive(body):
                        if head in accepting:
                            initial, finals = accepting[head]
                            if action[initial] not in finals:
                                continue
                        if action not in variants[head]:
                            variants[head][action] = Variable((head, action))
                            changed = True
                        productions.add(Production(variants[head][action], children))
        for variant in variants[start].values():
            productions.add(Production(start, [variant]))
        return CFG(start_symbol=start, productions=productions)
