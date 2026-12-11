# LSF10.1 bjobs -l: read the submission record, never infer slots from a dash.
{ text=text " " $0 }
END {
    gsub(/[[:space:]]+/," ",text)
    if(index(text,"Job <" job ">,")==0)exit 1
    # Command text may contain arbitrary numbers; examine only the submission
    # record, which begins after the Job/Command header and ends at its semicolon.
    start=index(text,"Submitted from host <")
    if(!start)exit 1
    text=substr(text,start)
    stop=index(text,";")
    if(!stop)exit 1
    text=substr(text,1,stop-1)
    n=split(text,parts,",")
    for(i=1;i<=n;i++) {
        value=parts[i]
        if(value ~ /^[ ]*[1-9][0-9]*[ ]+Task\(s\)[ ]*$/) {
            sub(/^[ ]*/,"",value);sub(/[ ]+Task\(s\)[ ]*$/,"",value)
            slots=value;found++
        }
    }
    if(found!=1)exit 1
    print slots
}
