find_package(Python3 3.10 REQUIRED COMPONENTS Interpreter)

# Keep the existing ../config paths used by the viewer and headless pipelines.
file(GLOB generators CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/gen_*.py")
set(configs)
foreach(generator IN LISTS generators)
    get_filename_component(name "${generator}" NAME_WE)
    string(REGEX REPLACE "^gen_" "" name "${name}")
    set(output "${PROJECT_SOURCE_DIR}/config/${name}.json")
    set(dependencies "${generator}" pipeline.py cameras.py)
    if(name MATCHES "^calibration_(dust3r|mast3r)$")
        list(APPEND dependencies calibration_3r.py)
    endif()
    add_custom_command(
        OUTPUT "${output}"
        COMMAND Python3::Interpreter "${generator}" "${output}"
        DEPENDS ${dependencies}
        VERBATIM
    )
    list(APPEND configs "${output}")
endforeach()

add_custom_target(stargazer_configs ALL DEPENDS ${configs})
