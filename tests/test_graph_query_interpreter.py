"""Static and dynamic semantics of the graph query language."""

import pytest

from project.task11 import program_to_tree
from project.task12 import exec_program, exec_tree, infer_types, typing_program

GRAPH = """
let g is graph
add edge (1, "a", 2) to g
add edge (2, "a", 3) to g
add edge (3, "b", 4) to g
add edge (4, "b", 5) to g
"""


def test_inference_does_not_execute_queries(monkeypatch):
    def fail(*args):
        pytest.fail("type checking executed a query")

    monkeypatch.setattr("project.task12.matrix_based_cfpq", fail)
    program = f"""{GRAPH}
    let s = "a" . t | "b"^[0]
    let t = s . "b"
    let p = ("a" | "b")^[1..]
    let q = p & s
    let r = return u where u reachable from v in g by q
    let pairs = for v in r return u, v where u reachable from v in g by p
    """
    tree, valid = program_to_tree(program)
    assert valid and typing_program(program)
    assert infer_types(tree) == {
        "g": "graph",
        "s": "RSM",
        "t": "RSM",
        "p": "FA",
        "q": "RSM",
        "r": "Set<int>",
        "pairs": "Set<int * int>",
    }


@pytest.mark.parametrize(
    "statement, message",
    [
        ("let n = missing", "undefined variable 'missing'"),
        ("add vertex 1 to unknown", "undefined variable 'unknown'"),
        ("let x = 1 add vertex 1 to x", "not a graph"),
        ('let e = ("a", "b", 2)', "expected int"),
        ("let e = (1, 2, 3)", "expected char"),
        ('let s = [1, "a"]', "expected int"),
        ("add edge 1 to g", "expected edge"),
        ('remove vertex "a" from g', "expected int"),
        ("remove vertices 1 from g", "expected Set<int>"),
        ('let q = "a"^[2..1]', "invalid repetition range"),
        ('let q = g . "a"', "got graph"),
        ('let p = "a" . p let q = p^[0..] & (p | "b")', "cannot intersect"),
        (
            'let r = return u where u reachable from v in g by (p) let p = r . "a"',
            "cyclic definition",
        ),
        ('let r = return z where u reachable from v in g by "a"', "unknown return"),
        (
            'let r = for z in [1] return v where u reachable from v in g by "a"',
            "unknown filter",
        ),
        (
            'let r = for v in 1 return v where u reachable from v in g by "a"',
            "expected Set<int>",
        ),
        ("let r = return v where u reachable from v in g by [1]", "got Set<int>"),
    ],
)
def test_type_errors(statement, message):
    program = "let g is graph\n" + statement
    tree, valid = program_to_tree(program)
    assert valid and not typing_program(program)
    with pytest.raises(TypeError, match=message):
        infer_types(tree)
    with pytest.raises(TypeError, match=r"line 2:\d+"):
        exec_program(program)


@pytest.mark.parametrize("statement", ["let x =", "let x = 1 @", 'let x = "a"^[2]'])
def test_syntax_errors_have_locations(statement):
    assert not typing_program(statement)
    with pytest.raises(SyntaxError, match="line 1:"):
        exec_program(statement)


def test_graph_updates_and_select_snapshots():
    program = """
    let g is graph
    let i = 9
    let label = "a"
    let e = (1, label, 2)
    add vertex i to g
    add edge e to g
    add edge (1, "b", 2) to g
    let before = return t where t reachable from s in g by label
    let alias = before
    remove edge e from g
    let after = return t where t reachable from s in g by label
    let sources = return s where t reachable from s in g by "b"
    remove vertices alias from g
    remove vertex i from g
    let remaining = return t where t reachable from s in g by label^[0..0]
    """
    tree, valid = program_to_tree(program)
    assert valid
    expected = {"before": {2}, "after": set(), "sources": {1}, "remaining": {1}}
    assert exec_tree(tree) == expected
    assert exec_tree(tree) == expected


def test_nested_queries_and_empty_filters():
    program = f"""{GRAPH}
    let r = for t in [3, 4] for s in
        return y where y reachable from x in g by "a"
        return t, s where t reachable from s in g by "b"
    let none = return t where t reachable from s in g by "z"
    let empty = for s in none return t where t reachable from s in g by "a"
    remove vertices return t where t reachable from s in g by "b" from g
    let left = return t where t reachable from s in g by "b"
    """
    assert exec_program(program) == {
        "r": {(3, 4)},
        "none": set(),
        "empty": set(),
        "left": set(),
    }


def test_rebinding_preserves_previous_language_and_replaces_result():
    program = f"""{GRAPH}
    let p = "a"
    let q = p . p
    let p = "b"
    let r = return t where t reachable from s in g by p
    let saved = for s in r return t where t reachable from s in g by p
    let r = return t where t reachable from s in g by q
    """
    assert exec_program(program) == {"saved": {5}, "r": {3}}


def test_forward_rule_is_resolved_with_or_without_parentheses():
    program = f"""{GRAPH}
    let direct = return t where t reachable from s in g by p
    let grouped = return t where t reachable from s in g by (p)
    let p = "a" . "a"
    """
    assert exec_program(program) == {"direct": {3}, "grouped": {3}}


@pytest.mark.parametrize(
    "expression, expected",
    [
        ('"a"^[0]', {1}),
        ('"a"^[2..2]', {3}),
        ('"a"^[0..1]', {1, 2}),
        ('"a"^[1..2]', {2, 3}),
        ('"a"^[2..] . "b"^[1..]', {4, 5}),
        ('"a" | "a" . "a"', {2, 3}),
        ("p", {1, 5}),
        ("p & letters", {5}),
        ("letters & p", {5}),
        ('p & (letters & ("a"^[2..2] . "b"^[2..2]))', {5}),
        ('(p & "a"^[0..]) . "a"', {2}),
        ('p^[0..] . "a"', {2}),
        ('("a" & "b")^[0..]', {1}),
        ('"a" & "a"^[250..250]', set()),
    ],
)
def test_language_operators(expression, expected):
    program = f"""{GRAPH}
    let p = "a" . tail | "a"^[0..0]
    let tail = p . "b"
    let letters = ("a" | "b")^[1..]
    let r = for s in [1] return t where t reachable from s in g by {expression}
    """
    assert exec_program(program) == {"r": expected}


def test_repeated_return_variable():
    program = f"""{GRAPH}
    let r = return t, t where t reachable from s in g by "a"
    """
    assert exec_program(program) == {"r": {(2, 2), (3, 3)}}


def test_intersection_requires_the_same_word_on_parallel_edges():
    program = f"""{GRAPH}
    add edge (1, "b", 2) to g
    let r = return t, s where t reachable from s in g by "a" & "b"
    let both = return t, s where t reachable from s in g by ("a" | "b") & "a"
    """
    assert exec_program(program) == {"r": set(), "both": {(1, 2), (2, 3)}}


def test_intersection_inside_a_recursive_definition():
    program = f"""{GRAPH}
    let p = ("a" . p . "b" | "a"^[0]) & ("a" | "b")^[0..3]
    let r = return t, s where t reachable from s in g by p
    """
    assert exec_program(program) == {
        "r": {(1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (2, 4)}
    }


def test_explicit_isolated_vertices_do_not_change_graph():
    program = """
    let g is graph
    let r = for s in [8, 9] for t in [9] return t, s where t reachable from s in g by "a"^[0]
    let nodes = return t where t reachable from s in g by "a"^[0]
    """
    assert exec_program(program) == {"r": {(9, 9)}, "nodes": set()}
