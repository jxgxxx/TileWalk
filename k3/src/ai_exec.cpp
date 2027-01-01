#include "kernel_support.h"
#include <cstdio>
int main(int argc,char**argv){try{
 require(argc>1,"usage: ai_exec program [args]");pin();
 execvp(argv[1],argv+1);perror("execvp");return 1;
 }catch(const std::exception&e){fprintf(stderr,"%s\n",e.what());return 1;}}
