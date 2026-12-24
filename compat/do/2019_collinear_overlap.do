* Columns omitted as collinear when interactions overlap without their main effects ([U] 11.4.3,
* [R] regress), and the partial sums of squares of anova and manova that depend on them.
* Data of case 2018.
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
gen x2 = 2 * x
gen d2 = g == 2
gen y2 = 5 + .4 * x * f - z + round(invnormal(runiform()), .01)
gen u = 1 + (runiform() > .4) + (runiform() > .6)
gen byte yb = y > 12 + z
capture program drop kept
program kept
  local names : colfullnames e(b)
  foreach n of local names {
    display "`n'"
  }
end

display "=== regress: two interactions with the same factor"
regress y c.x#i.g c.x#i.f
quietly regress y i.g#i.f i.g#i.h
kept
quietly regress y c.x#i.f c.x#i.g
kept
quietly regress y i.g#i.h i.g#i.f
kept
quietly regress y i.f#i.g i.h#i.g
kept
quietly regress y i.g#i.f i.f#i.h i.g#i.h
kept
quietly regress y i.g#i.f i.w#i.h
kept
quietly regress y i.f#i.g c.x#i.g c.x#i.f
kept
quietly regress y ib2.g#i.f ib2.g#i.h
kept
quietly regress y c.x#ib2.g c.x#ib2.f
kept
display "=== terms with fewer variables first"
quietly regress y c.x#i.g#i.f c.x#i.h
kept
quietly regress y i.g#i.f#i.u i.f#i.h
kept
quietly regress y c.x#i.g x2
kept
quietly regress y c.x#i.g#i.f c.x#i.g#i.h
kept
display "=== factor variables and copies of a variable"
quietly regress y i.g x x2
kept
quietly regress y i.g d2
kept
quietly regress y d2 i.g
kept
quietly regress y x x2
kept
quietly regress y c.x#c.z c.x2#c.z
kept
display "=== noconstant, weights, sample"
quietly regress y i.g#i.f i.g#i.h, noconstant
kept
quietly regress y i.f#i.g i.f#i.h, noconstant
kept
quietly regress y i.g#i.f, noconstant
kept
quietly regress y c.x#i.g c.x#i.f, noconstant
kept
quietly regress y i.g#i.f i.g#i.h [fweight=w]
kept
quietly regress y i.g#i.f i.g#i.h if !(g == 2 & f == 1)
kept
display "=== other commands"
quietly logit yb c.x#i.g c.x#i.f
kept
quietly poisson y i.g#i.f i.g#i.h
kept
quietly areg y c.x#i.f c.x#i.g, absorb(u)
kept
_rmcoll c.x#i.g c.x#i.f, expand
display "`r(varlist)'"
_rmcoll c.x#i.g#i.f c.x#i.h, expand
display "`r(varlist)'"
display "=== anova: overlapping terms"
anova y c.x#g c.x#f
anova y c.x#f c.x#g
anova y g#f g#h
anova y g#h g#f
anova y f g#f g#h
anova y f h g#f g#h
anova y g#f f#h g#h
anova y c.x#g c.x#f c.x#h
anova y g f c.x#g c.x#f
anova y c.x#g#f c.x#g#h
anova y u#g u#f u#h
anova y g|f g#h
anova y w#f w#h
display "=== different sizes, and a term that contains two others"
anova y c.x#g#f c.x#h
anova y g#f#u f#h
anova y g#f g#h f#g#h
anova y g#h g#f f#g#h
anova y g#f g#h f#h f#g#h
anova y g#f g#h#u
display "=== sequential and weights"
anova y c.x#g c.x#f, sequential
anova y c.x#g#f c.x#h, sequential
anova y g#f g#h, sequential
anova y g#f g#h [fweight=w]
quietly anova y c.x#g c.x#f [aweight=w]
display %9.0g e(ss_1) " " e(df_1) " " %9.0g e(ss_2) " " e(df_2)
display "=== empty cells"
anova y f g#f if !(g == 2 & f == 1)
anova y g g#f if !(g == 2 & f == 1)
anova y f g g#f if !(g == 2 & f == 1)
anova y c.x c.x#g#f if !(g == 2 & f == 1)
anova y g#f g#h if !(g == 2 & f == 1)
anova y g#h g#f f#g#h if !(g == 2 & f == 1)
display "=== manova"
manova y y2 = g#f g#h
manova y y2 = c.x#g c.x#f
manova y y2 = f g#f if !(g == 2 & f == 1)
manovatest g#f
