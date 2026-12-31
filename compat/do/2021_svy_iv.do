* Survey rank checks and clustered 2SLS. All data generated here.
version 14
clear all
set obs 240
gen int id = ceil(_n/8)
gen int t = mod(_n-1,8)+1
gen double z = mod(11*id + 17*t + id*t,31)/10
gen double w = 1 + mod(_n,5)
gen double x = z + mod(7*id + t*t,17)/10
gen double y = 2 + 1.4*x - 0.4*w + 0.2*id + 0.6*t + mod(13*id + 19*t + 3*id*t,37)/10
gen int k = mod(2*id+t,5) + floor(x)
gen byte d = mod(7*id+3*t+2*id*t,17) < (4 + 1.5*x)

quietly ivregress 2sls y w (x = z), vce(cluster id)
display %14.10f _b[x] " " %14.10f _se[x]
quietly ivregress 2sls y w (x = z), vce(cluster id) small
display %14.10f _se[x] " " e(df_r)
gen byte one = 1
capture ivregress 2sls y w (x = z), vce(cluster one) small
display _rc

quietly svyset id [pw=w]
quietly replace x = . if mod(_n,13)==0
quietly svy: regress y x
display e(N) " " %14.10f _b[x] " " %14.10f _se[x]
quietly svy: logit d x
display %10.6f _b[x] " " %10.6f _se[x]
quietly svy: probit d x
display %10.6f _b[x] " " %10.6f _se[x]
quietly svy: cloglog d x
display %10.6f _b[x] " " %10.6f _se[x]
quietly svy: poisson k x
display %10.6f _b[x] " " %10.6f _se[x]

quietly replace x = .a if id==4
quietly svy: regress y x
display e(N) " " e(N_psu) " " e(df_r) " " %10.6f _se[x]
gen byte domain = id <= 20
quietly replace x = . if !domain
quietly svy, subpop(domain): regress y x
display e(N) " " e(N_sub) " " e(N_psu) " " %10.6f _se[x]
quietly svy, subpop(domain): regress y x if id != 30
display e(N) " " e(N_sub) " " e(N_psu) " " %10.6f _se[x]
