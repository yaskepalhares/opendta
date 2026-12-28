* Probe the messages and return code for a changed translation (issue 153).
clear
capture noisily file open h using odta_latin.txt, write binary replace
capture noisily file write h %3s "caf" %1bu (233)
capture noisily file close h
capture noisily unicode encoding set latin1
capture noisily unicode translate odta_latin.txt
capture noisily unicode retranslate odta_latin.txt
capture noisily type odta_latin.txt
capture noisily file open h using odta_latin.txt, write text replace
capture noisily file write h "edited" _n
capture noisily file close h
capture noisily unicode retranslate odta_latin.txt
display _rc
capture noisily type odta_latin.txt
capture noisily unicode retranslate odta_latin.txt, replace
capture noisily type odta_latin.txt
capture erase odta_latin.txt
capture erase bak.stunicode/odta_latin.txt
capture erase bak.stunicode/odta_latin.txt.sha256
