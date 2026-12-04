#define NVRTC_GET_TYPE_NAME 1
#include <nvrtc.h>

#include <iostream>
#include <string>

int main()
{
    std::string type_name;
    if (nvrtcGetTypeName<unsigned int>(&type_name) != NVRTC_SUCCESS ||
        type_name != "unsigned int") {
        std::cerr << "NVRTC type-name helper returned: " << type_name << '\n';
        return 1;
    }
    if (nvrtcGetTypeName<int>(nullptr) != NVRTC_ERROR_INTERNAL_ERROR) {
        std::cerr << "NVRTC type-name helper accepted a null output\n";
        return 1;
    }
    std::cout << "PASS optional NVRTC C++ type-name helper: " << type_name
              << '\n';
    return 0;
}
