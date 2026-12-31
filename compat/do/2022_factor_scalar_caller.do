* Selected levels, explicit scalar lookup and program versions.
version 14
clear all
set obs 30
gen g = mod(_n,3)+1
gen x = mod(_n,5)
gen y = x*3 + g*2 + mod(_n,7)
quietly regress y x 2.g
display %10.6f _b[2.g]
quietly regress y x 1.g 2.g
display %10.6f _b[2.g]
fvset base 2 g
quietly regress y x 2.g
display _b[2.g] " " %10.6f _b[x]
quietly regress y x 2bn.g
display %10.6f _b[2.g]

mata: st_numscalar("x", 42)
display x " " scalar(x) " " scalar(x+1)
gen z = scalar(x) + x
display z[1] " " z[2]
capture display scalar(y)
display _rc

program define innercheck
    version 9
    display _caller() " " c(version)
end
program define outercheck
    version 11
    innercheck
    display _caller() " " c(version)
end
version 13: outercheck
mata: mata set matastrict on
mata: marker = 5
mata: mata drop marker

* Include in the current macro scope, with and without a space after the comma.
tempname fh
quietly file open `fh' using odta_include.mata, write text replace
file write `fh' "local included 77" _n
file close `fh'
quietly include "odta_include.mata", adopath
display "`included'"
local included
quietly include odta_include.mata,ado
display "`included'"
erase odta_include.mata
