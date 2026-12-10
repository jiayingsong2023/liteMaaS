#include <hip/hip_runtime.h>

#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <sys/wait.h>
#include <unistd.h>

__global__ void add(int* value, int increment) {
    *value += increment;
}

static bool check(hipError_t status, const char* step) {
    if (status == hipSuccess) {
        return true;
    }
    std::fprintf(stderr, "%s: %s (%d)\n", step, hipGetErrorName(status), status);
    return false;
}

static bool gpu_add(void* ptr, int increment) {
    add<<<1, 1>>>(static_cast<int*>(ptr), increment);
    return check(hipGetLastError(), "launch") && check(hipDeviceSynchronize(), "synchronize");
}

static int import_buffer() {
    hipIpcMemHandle_t handle{};
    if (std::fread(&handle, 1, sizeof(handle), stdin) != sizeof(handle)) {
        return 2;
    }
    void* mapped = nullptr;
    if (!check(hipSetDevice(0), "import hipSetDevice")
        || !check(hipIpcOpenMemHandle(&mapped, handle, hipIpcMemLazyEnablePeerAccess), "hipIpcOpenMemHandle")) {
        return 3;
    }
    bool modified = gpu_add(mapped, 25);
    bool unmapped = check(hipIpcCloseMemHandle(mapped), "hipIpcCloseMemHandle");
    return modified && unmapped ? 0 : 4;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "import") == 0) {
        return import_buffer();
    }
    int fds[2];
    if (pipe(fds) != 0) {
        std::perror("pipe");
        return 1;
    }
    // Spawn before initializing HIP. The importer receives only the opaque handle.
    pid_t child = fork();
    if (child == 0) {
        close(fds[1]);
        if (dup2(fds[0], STDIN_FILENO) < 0) {
            _exit(127);
        }
        close(fds[0]);
        execl(argv[0], argv[0], "import", static_cast<char*>(nullptr));
        _exit(127);
    }
    close(fds[0]);
    if (child < 0) {
        std::perror("fork");
        close(fds[1]);
        return 1;
    }
    std::signal(SIGPIPE, SIG_IGN);
    void* allocation = nullptr;
    hipIpcMemHandle_t handle{};
    bool exported = check(hipSetDevice(0), "export hipSetDevice")
        && check(hipMalloc(&allocation, sizeof(int)), "hipMalloc")
        && check(hipMemset(allocation, 0, sizeof(int)), "hipMemset")
        && gpu_add(allocation, 17)
        && check(hipIpcGetMemHandle(&handle, allocation), "hipIpcGetMemHandle")
        && write(fds[1], &handle, sizeof(handle)) == sizeof(handle);
    close(fds[1]);

    int status = 0;
    pid_t waited;
    do {
        waited = waitpid(child, &status, 0);
    } while (waited < 0 && errno == EINTR);
    bool imported = waited == child && WIFEXITED(status) && WEXITSTATUS(status) == 0;
    int observed = -1;
    bool read_back = exported && imported
        && check(hipMemcpy(&observed, allocation, sizeof(int), hipMemcpyDeviceToHost), "hipMemcpy");
    bool freed = allocation == nullptr || check(hipFree(allocation), "hipFree after importer exit");
    bool passed = read_back && freed && observed == 42;
    std::printf("{\"passed\":%s,\"exported\":%s,\"importer_closed\":%s,\"observed\":%d,\"freed\":%s}\n",
                passed ? "true" : "false", exported ? "true" : "false",
                imported ? "true" : "false", observed, freed ? "true" : "false");
    return passed ? 0 : 1;
}
