* VERIFY: caller locals, pending results, immediate s() and quoted equation stripes.
clear all
display d(31 Dec 2026) == td(31dec2026)
program nested, sclass
    sreturn local nested "second"
    c_local caller "yes"
end
program outer, sclass
    sreturn local outer "first"
    nested
    display "`caller' `s(outer)' `s(nested)'"
end
outer
program pending, rclass
    tokenize x y
    return local args "`*'"
    display "`return(args)'"
end
pending
local later "\`word'"
local word done
display "`later'"
matrix b = (1,0)
matrix colnames b = x z
matrix V = diag((4,0))
matrix colnames V = x z
matrix rownames V = x z
_ms_findomitted b V
local names: colnames b
local eq: coleq b, q
display `"`names' `eq'"'
display rowsof("b") + diag0cnt(V)
program fitted, eclass
    ereturn post b V, depname(y) obs(20)
    ereturn scalar df_r = 12
    ereturn local cmd "fitted"
end
fitted
confirm matrix e(b)
confirm scalar e(N)
display _b[x] " " _se[x] " " e(N)
display ustrregexm("abc","^*abc") " " ustrregexm("abc","(")
program inspect
    version 11
    display _caller() " " c(version)
end
version 14: inspect
