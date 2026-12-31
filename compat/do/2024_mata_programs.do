* VERIFY: Mata aliases, implicit locals, class references and panel calculations.
clear all
local scale 2
mata:
x = (1,2,3,4)'
x :~= `scale'
(x ~= x)
info = panelsetup((1,1,2,2)',1)
panelsum(x, info)
panelsum(x, x, info)
panelsubmatrix(x, 2, info)
cross(1, x)
cross(x, 1, x, 1)
edittozerotol((.01,.1),.01)
real scalar twice(real scalar n) {
    return(n*2)
}
p = &twice()
(*p)(4)
class Box {
    real scalar value
    void change()
}
void Box::change() {
    real scalar other
    other = 7
    ::swap(this.value, other)
}
b = Box()
b.change()
b.value
real rowvector unsetlocal() {
    real matrix q
    pragma unset q
    return((rows(q), cols(q)))
}
unsetlocal()
end
tempname fh
file open `fh' using "odta_reader.txt", write text
file write `fh' "header" _n
file close `fh'
mata:
path = findfile("odta_reader.txt")
h = fopen(path, "r")
fget(h)
rows(fget(h))
fclose(h)
end
erase "odta_reader.txt"
