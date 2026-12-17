from antlr4 import CommonTokenStream, InputStream, ParserRuleContext, ParseTreeWalker
from antlr4.error.ErrorListener import ErrorListener
from antlr4.tree.Tree import TerminalNode

from project.lang.antlr.GraphQueryLexer import GraphQueryLexer
from project.lang.antlr.GraphQueryListener import GraphQueryListener
from project.lang.antlr.GraphQueryParser import GraphQueryParser


class _SyntaxErrors(ErrorListener):
    def __init__(self):
        super().__init__()
        self.first = None

    def syntaxError(self, recognizer, offendingSymbol, line, column, msg, e):
        if self.first is None:
            self.first = f"line {line}:{column + 1} {msg}"


class _NodesCounter(GraphQueryListener):
    def __init__(self):
        super().__init__()
        self.count = 0

    def enterEveryRule(self, ctx: ParserRuleContext):
        self.count += 1

    def visitTerminal(self, node: TerminalNode):
        self.count += 1


class _ProgramPrinter(GraphQueryListener):
    def __init__(self):
        super().__init__()
        self.tokens: list[str] = []

    def visitTerminal(self, node: TerminalNode):
        if node.getSymbol().type != GraphQueryParser.EOF:
            self.tokens.append(node.getText())

    def exitStmt(self, ctx: GraphQueryParser.StmtContext):
        self.tokens.append("\n")


def program_to_tree(
    program: str, *, strict: bool = False
) -> tuple[GraphQueryParser.ProgContext, bool]:
    errors = _SyntaxErrors()

    lexer = GraphQueryLexer(InputStream(program))
    lexer.removeErrorListeners()
    lexer.addErrorListener(errors)

    parser = GraphQueryParser(CommonTokenStream(lexer))
    parser.removeErrorListeners()
    parser.addErrorListener(errors)

    tree = parser.prog()
    if strict and errors.first:
        raise SyntaxError(errors.first)
    return tree, errors.first is None


def nodes_count(tree: ParserRuleContext) -> int:
    counter = _NodesCounter()
    ParseTreeWalker.DEFAULT.walk(counter, tree)
    return counter.count


def tree_to_program(tree: ParserRuleContext) -> str:
    printer = _ProgramPrinter()
    ParseTreeWalker.DEFAULT.walk(printer, tree)
    return " ".join(printer.tokens).replace(" \n ", "\n").strip()
