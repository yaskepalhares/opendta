* regress and test after anova ([R] anova postestimation), the names of interactions in
* matrix list, and the options that anova and manova refuse. Data generated here.
version 14
clear
set seed 2018
set obs 60
gen g = 1 + mod(_n * 7, 3)
gen f = 1 + mod(int(_n / 2), 2)
gen x = round(10 * runiform() + g, .1)
gen z = round(5 * runiform(), .1)
gen e = round(2 * invnormal(runiform()), .01)
gen y = 10 + .8 * x - .5 * x * (f == 2) + 1.5 * (g == 2) + z + e
gen h = 1 + (mod(_n * 5, 13) > 6)
gen w = 1 + mod(_n, 4)
replace y = . in 58
capture program drop tt
program tt
  capture noisily `0'
  display "rc=" _rc
end

display "=== regress after anova"
anova y g f c.x#f
regress
regress, level(90) noheader
display "`e(cmd)'"
display "=== test with terms"
test g
display %9.0g r(ss) " " r(df) " " %9.0g r(rss) " " r(df_r) " " %9.0g r(F) " " r(p)
test f#c.x
test c.x#f
test i.g
test g f
display %9.0g r(ss) " " r(df) " " %9.0g r(rss) " " r(df_r) " " %9.0g r(F) " " r(p)
test g / f
display %9.0g r(ss) " " r(df) " " %9.0g r(rss) " " r(df_r) " " %9.0g r(F) " " r(p)
test g f / c.x#f
test f / g c.x#f
tt test g f f#x
tt test f#x
tt test h
tt test g / f#x
tt test / g
tt test g /
tt test g, notest
tt test g, foo
display "=== coefficients"
test 2.g
test 2.g 3.g
test 2.g = 3.g
test 1.f#c.x = 2.f#c.x
testparm c.x#f
display "=== a continuous variable alone"
anova y g f c.x
test x
test c.x
test c.x g
test f g g
tt test g x
display "=== design matrix"
test, showorder
matrix A = (0,1,-1,0,0,0,0)
test, test(A)
matrix A = (0,1,-1,0,0,0,0\0,1,0,0,-1,0,0\1,0,0,0,0,0,0)
test, test(A)
matrix C = (0,.5,-1.25,0,0,2,1)
test, test(C)
matrix B = (0,1,-1)
tt test, test(B)
tt test, test(nada)
tt test, mtest
display "=== stored estimates"
estimates store m1
quietly regress y x
tt test g
quietly estimates restore m1
test g
regress, noheader
display "=== sequential, weights, empty cells"
quietly anova y g f c.x#f, sequential
test g
test f
quietly anova y g f [fweight=w]
test g
regress
quietly anova y g f [aweight=w] if g < 3
test g
regress
quietly anova y g#f if !(g == 2 & f == 1)
test g#f
display "=== nested terms and error terms"
quietly anova y g / h|g / f
test g
test h|g
test h#g
test g / h|g
test 2.h#2.g
test, showorder
regress
matrix list e(b)
quietly anova y g h|g w|h|g
regress, noheader
test h|g w|h|g
display "=== long labels"
quietly anova y g f h g#f g#h f#h g#f#h
test g h#g
test g f
test f f#h
test g#h f
test g#f / g g#h
test g f h g#f g#h f#h g#f#h
test g f h g#f g#h f#h g#f#h h
test g / g#f g#h g#f#h
display "=== several terms in larger models"
quietly anova y g##f##c.x
test g f
test g c.x
test g#f c.x
test g#c.x f#c.x
quietly anova y g h|g f
test g f
test f h|g
quietly anova y g f h g#f#h
test g f
quietly anova z g##f##h##c.x
test g f
test g f h
test f f#h
test g f#h
gen a_very_long_one = g
gen thirteen_char = h
gen twelve_chars = f
quietly anova y a_very_long_one thirteen_char twelve_chars a_very_long_one#thirteen_char#c.x
test twelve_chars
test a_very_long_one thirteen_char twelve_chars
test a_very_long_one / thirteen_char twelve_chars
test a_very_long_one#thirteen_char#c.x
display "=== names in matrix list"
quietly anova y g f c.x#f
matrix list e(b)
matrix list e(V)
quietly regress y i.g#c.z i.g#i.f#i.h
matrix list e(b)
matrix D = e(b)' * e(b)
matrix list D
quietly regress y i.a_very_long_one#c.z i.thirteen_char c.twelve_chars#c.z
matrix list e(b)
matrix list e(V)
matrix P = (1,2\3,4)
matrix colnames P = 1.abcdefgh#c.y a_very_long_one_name
matrix rownames P = 1.abcdefgh#c.y b
matrix list P
matrix rownames P = 1.a#c.bcdefghijk another_very_long_name
matrix list P
display "=== refused options"
gen y2 = 5 + .4 * x * f - z + round(invnormal(runiform()), .01)
tt anova y g f f#x, continuous(x)
tt anova y g f x, cont(x)
tt anova y g f, category(g f)
tt anova y g f, class(g f)
tt anova y g f, seq cont(x) foo
tt manova y y2 = g f, sequential
tt manova y y2 = g f, seq
tt manova y y2 = g f, partial
tt manova y y2 = g f x, continuous(x)
tt manova y y2 = g f, category(g)
capture noisily version 11: anova y g f x, continuous(x)
display _rc
capture version 10: anova y g f x, continuous(x)
display _rc " " e(df_m) " " %9.0g e(rss)
capture version 10: manova y y2 = g f x, continuous(x)
display _rc " " e(df_m)
