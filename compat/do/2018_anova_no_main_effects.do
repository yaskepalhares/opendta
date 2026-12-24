* anova and manova with interactions that enter without their main effects ([R] anova).
* Data generated here.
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

display "=== continuous by factor, neither main effect"
anova y g c.x#f
display "`e(varnames)' / `e(term_1)' / `e(term_2)'"
display e(df_1) " " %9.0g e(ss_1) " " e(df_2) " " %9.0g e(ss_2) " " e(rank)
display %9.0g _b[1.f#c.x] " " %9.0g _b[2.f#c.x] " " %9.0g _b[_cons]
predict double h1
summarize h1
anova y g f#c.x
anova y c.x#f
display "=== with one of the main effects"
anova y g c.x c.x#f
anova y g f c.x#f
display "=== with both main effects"
anova y g f c.x c.x#f
anova y f##c.x
display "=== two factors"
anova y g#f
display "`e(varnames)' / `e(term_1)'"
display %9.0g _b[2.g#1.f] " " %9.0g _b[3.g#2.f] " " %9.0g _b[_cons]
anova y g g#f
anova y f g#f
anova y c.x g#f
display "=== three components"
anova y c.x#g#f
anova y g f c.x#g#f
anova y g#f c.x#g#f
anova y g f c.x c.x#g#f
display "=== order of the terms"
anova y c.x#f c.x
anova y g#f g
anova y g#f f g, sequential
anova y g#f#h g#f
anova y g#f#h g f
display "=== two continuous variables"
anova y g c.x#c.z
anova y g c.x#c.x
anova y g c.x#c.z#f
anova y g c.x c.x#c.x
display "=== sequential, weights, empty cell"
anova y g c.x#f, sequential
anova y c.x#f g, sequential
anova y g c.x#f [fweight=w]
anova y g#f if !(g == 2 & f == 1)
anova y g c.x#g#f if !(g == 2 & f == 1)
display "=== nested"
tt anova y g c.x|f
tt anova y f c.x|f
tt anova y g|f
tt anova y f g|f
display "=== after anova"
quietly anova y g c.x#f
tt estat esize
display "=== manova"
gen y2 = 5 + .4 * x * f - z + round(invnormal(runiform()), .01)
manova y y2 = g c.x#f
manova y y2 = g#f
manova y y2 = g c.x c.x#f
manova y y2 = f g|f
