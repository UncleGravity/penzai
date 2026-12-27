# SPDX-License-Identifier: Apache-2.0
set(verify "${CMAKE_CURRENT_SOURCE_DIR}/fpga/verify")
add_test(NAME tables COMMAND python3 "${CMAKE_CURRENT_SOURCE_DIR}/fpga/scripts/gen_rtl_tables.py" --check)
add_test(NAME sources COMMAND bash "${verify}/check_sources.sh")
add_test(NAME engine_lint COMMAND bash "${verify}/lint/run.sh")
set_tests_properties(tables sources engine_lint PROPERTIES LABELS lint)

function(register_suites label directory)
    file(GLOB_RECURSE scripts CONFIGURE_DEPENDS "${verify}/${directory}/run.sh")
    foreach(script IN LISTS scripts)
        file(RELATIVE_PATH path "${verify}/${directory}" "${script}")
        get_filename_component(name "${path}" DIRECTORY)
        add_test(NAME "${label}/${name}" COMMAND bash "${script}")
        set_tests_properties("${label}/${name}" PROPERTIES LABELS "${label}")
    endforeach()
endfunction()
register_suites(sim sim)
register_suites(synth qor/yosys)

file(GLOB_RECURSE proofs CONFIGURE_DEPENDS "${verify}/formal/*.sby")
foreach(proof IN LISTS proofs)
    get_filename_component(name "${proof}" NAME_WE)
    add_test(NAME "formal/${name}" COMMAND sby -f -j 2
        --prefix "${CMAKE_CURRENT_BINARY_DIR}/sby/${name}" "${proof}"
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties("formal/${name}" PROPERTIES LABELS formal PROCESSORS 2)
endforeach()
