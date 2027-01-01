#include "kernel_support.h"
#include <cstdio>

int main(int argc, char** argv) {
    try {
        require(argc > 1, "usage: k3_worker program [args]");
        pin();
        execvp(argv[1], argv + 1);
        perror("execvp");
        return 1;
    } catch (const std::exception& error) {
        fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
