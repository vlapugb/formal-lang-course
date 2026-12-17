grammar GraphQuery;

prog : stmt* EOF ;

stmt : bind | add | remove | declare ;

declare : 'let' VAR 'is' 'graph' ;

bind : 'let' VAR '=' expr ;

remove : 'remove' kind=('vertex' | 'edge' | 'vertices') expr 'from' VAR ;

add : 'add' kind=('vertex' | 'edge') expr 'to' VAR ;

expr : NUM | CHAR | VAR | edge_expr | set_expr | regexp | select ;

set_expr : '[' expr (',' expr)* ']' ;

edge_expr : '(' expr ',' expr ',' expr ')' ;

// Alternatives are ordered by priority: '^' > '.' > '&' > '|'
regexp
    : CHAR
    | VAR
    | '(' regexp ')'
    | regexp op='^' myrange
    | regexp op='.' regexp
    | regexp op='&' regexp
    | regexp op='|' regexp
    ;

// The task 12 examples also use [0] for the empty word.
myrange : '[' lower=NUM (dots='..' upper=NUM? | {$lower.text == "0"}?) ']' ;

select : v_filter? v_filter? 'return' result+=VAR (',' result+=VAR)?
         'where' target=VAR 'reachable' 'from' source=VAR 'in' graph=VAR 'by' expr ;

v_filter : 'for' VAR 'in' expr ;

VAR : [a-z] [a-z0-9]* ;
NUM : '0' | [1-9] [0-9]* ;
CHAR : '"' [a-z] '"' ;

// Grammarinator serializes the EOF token of stored example trees as literal text
EOF_TEXT : '<EOF>' -> skip ;

NEWLINE : [\r\n]+ -> skip ;
WS : [ \t]+ -> skip ;
