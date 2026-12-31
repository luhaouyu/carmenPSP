# Dissidia: Final Fantasy (PSP, ULUS10437) native static recompilation module.

set(DISSIDIA_GENERATED_DIR "${PROJECT_SOURCE_DIR}/generated/dissidia" CACHE PATH "Folder with mhf_recomp output for Dissidia Final Fantasy")

file(GLOB dissidia_generated_sources CONFIGURE_DEPENDS "${DISSIDIA_GENERATED_DIR}/*.cpp")
if(NOT dissidia_generated_sources)
    message(FATAL_ERROR "No generated C++ files found in ${DISSIDIA_GENERATED_DIR}")
endif()

add_library(dissidia_generated STATIC ${dissidia_generated_sources})
target_include_directories(dissidia_generated PRIVATE "${DISSIDIA_GENERATED_DIR}")
target_link_libraries(dissidia_generated PRIVATE mhf_psp_runtime)
if(MSVC)
    target_compile_options(dissidia_generated PRIVATE /w /bigobj /O1)
else()
    target_compile_options(dissidia_generated PRIVATE -w -O1)
endif()

mhf_add_game_program(dissidiaff
    host/main.cpp
    host/dissidia_hle.cpp
    host/jni_bridge.cpp
)
target_include_directories(dissidiaff PRIVATE "${DISSIDIA_GENERATED_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/host")
target_link_libraries(dissidiaff PRIVATE
    dissidia_generated
    mhf_psp_runtime
    mhf_psp_tools
    mhf_core
    mhf_prx
)
if(TARGET mhf_psp_frontend)
    target_link_libraries(dissidiaff PRIVATE mhf_psp_frontend)
endif()
mhf_psp_copy_fonts(dissidiaff)
mhf_target_warnings(dissidiaff)
