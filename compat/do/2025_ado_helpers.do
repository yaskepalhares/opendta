* VERIFY: command helpers and the display class used in ado files.
clear all
program parser
    syntax anything [, SE Level(integer 95)]
    display "`anything' `se' `level'"
end
parser x w, se
local fields "alpha(beta gamma) tail"
gettoken first rest : fields, bind
display "`first'"
tempname tab
.`tab' = ._tab.new, col(3) lmargin(1)
.`tab'.width 8 | 6 6 |
.`tab'.pad . 1 0
.`tab'.sep, top
.`tab'.titles "Name" "First" "x"
.`tab'.sep, middle
.`tab'.row "one" 21 33
.`tab'.sep, bottom
matrix A = (1\2)
matrix rownames A = x _cons
matrix B = (3\4)
matrix rownames B = y _cons
mat_capp C : A B, miss(.y) cons ts
local names: rownames C
display "`names'"
display C[2,1] " " C[2,2] " " C[3,2]
