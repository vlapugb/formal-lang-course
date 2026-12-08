import pytest

from project.task11 import nodes_count, program_to_tree, tree_to_program

EXAMPLE = """
let g is graph

add edge (1, "a", 2) to g
add edge (2, "a", 3) to g
add edge (3, "a", 1) to g
add edge (1, "c", 5) to g
add edge (5, "b", 4) to g
add edge (4, "b", 5) to g

let q = "a"^[1..3] . q . "b"^[2..3] | "c"

let r1 = for v in [2] return u where u reachable from v in g by q

add edge (5, "d", 6) to g

let r2 = for v in [2,3] return u,v where u reachable from v in g by (q . "d")
"""

VALID = [
    "",
    "let g is graph",
    "let x = 0",
    'let x = "a"',
    "let s = [1, 2, 3]",
    'add vertex 1 to g\nremove vertices [1, 2] from g\nremove edge (1, "a", 2) from g',
    'let q = ("a" | "b")^[0..] & x',
    "let r = return u where u reachable from v in g by q",
    "let r = for a in [1] for b in [2] return a, b where b reachable from a in g by q",
    EXAMPLE,
]

INVALID = [
    "let",
    "let x 5",
    "let 1x = 5",
    "let G is graph",
    "let x = 01",
    'add edge (1 "a" 2) to g',
    "let s = [1 2]",
    "let s = []",
    'let q = "ab"',
    'let q = "a"^[..2]',
    "let r = for v in [1] return u where u reachable from v in g",
    "let let = 1",
]


@pytest.mark.parametrize("program", VALID)
def test_valid(program: str):
    _, is_valid = program_to_tree(program)
    assert is_valid


@pytest.mark.parametrize("program", INVALID)
def test_invalid(program: str):
    _, is_valid = program_to_tree(program)
    assert not is_valid


@pytest.mark.parametrize("program", VALID)
def test_round_trip(program: str):
    tree, _ = program_to_tree(program)
    restored = tree_to_program(tree)
    tree_after, is_valid = program_to_tree(restored)
    assert is_valid
    assert nodes_count(tree) == nodes_count(tree_after)
    assert tree_to_program(tree_after) == restored


def test_nodes_count_simple():
    # prog, stmt, declare, 'let', VAR, 'is', 'graph', EOF
    tree, _ = program_to_tree("let g is graph")
    assert nodes_count(tree) == 8


def test_tree_to_program_text():
    tree, _ = program_to_tree('let   g is graph\n\n\nadd edge (1,"a",2) to g')
    assert tree_to_program(tree) == 'let g is graph\nadd edge ( 1 , "a" , 2 ) to g'


def test_precedence():
    tree, _ = program_to_tree('let q = "a" | "b" . "c"^[1..2]')
    regexp = tree.stmt(0).bind().expr().regexp()
    # top-level operator is union
    assert regexp.getChild(1).getText() == "|"
