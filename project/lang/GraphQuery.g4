grammar GraphQuery;

prog : stmt* EOF ;

stmt : bind | add | remove | declare ;

declare : 'let' VAR 'is' 'graph' ;

bind : 'let' VAR '=' expr ;

remove : 'remove' ('vertex' | 'edge' | 'vertices') expr 'from' VAR ;

add : 'add' ('vertex' | 'edge') expr 'to' VAR ;

expr : NUM | CHAR | VAR | edge_expr | set_expr | regexp | select ;

set_expr : '[' expr (',' expr)* ']' ;

edge_expr : '(' expr ',' expr ',' expr ')' ;

// Alternatives are ordered by priority: '^' > '.' > '&' > '|'
regexp
    : CHAR
    | VAR
    | '(' regexp ')'
    | regexp '^' myrange
    | regexp '.' regexp
    | regexp '&' regexp
    | regexp '|' regexp
    ;

myrange : '[' NUM '..' NUM? ']' ;

select : v_filter? v_filter? 'return' VAR (',' VAR)? 'where' VAR 'reachable' 'from' VAR 'in' VAR 'by' expr ;

v_filter : 'for' VAR 'in' expr ;

VAR : [a-z] [a-z0-9]* ;
NUM : '0' | [1-9] [0-9]* ;
CHAR : '"' [a-z] '"' ;

// Grammarinator serializes the EOF token of stored example trees as literal text
EOF_TEXT : '<EOF>' -> skip ;

NEWLINE : [\r\n]+ -> skip ;
WS : [ \t]+ -> skip ;
