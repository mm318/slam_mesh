# Keep Basalt's matrix dumps behind its existing debug switch. Runtime startup
# and health reporting are handled by the application, without redirecting cout.
set(path "${BASALT_SOURCE_DIR}/src/vi_estimator/sqrt_keypoint_vio.cpp")
file(READ "${path}" source)
set(original_source "${source}")

function(basalt_debug_output before)
  set(after "  if (config.vio_debug) {\n${before}\n  }")
  string(FIND "${source}" "${after}" patched)
  if(patched EQUAL -1)
    string(FIND "${source}" "${before}" found)
    if(found EQUAL -1)
      message(FATAL_ERROR "Pinned Basalt debug-output patch no longer matches upstream")
    endif()
    string(REPLACE "${before}" "${after}" source "${source}")
    set(source "${source}" PARENT_SCOPE)
  endif()
endfunction()

basalt_debug_output([=[  std::cout << "marg_H (sqrt:" << marg_data.is_sqrt << ")\n"
            << marg_data.H << std::endl;]=])
basalt_debug_output([=[        std::cout << "Setting up filter: t_ns " << last_state_t_ns << std::endl;
        std::cout << "T_w_i\n" << T_w_i_init.matrix() << std::endl;
        std::cout << "vel_w_i " << vel_w_i_init.transpose() << std::endl;]=])
basalt_debug_output([=[    std::cout << "Finished VIOFilter " << std::endl;]=])

if(NOT source STREQUAL original_source)
  file(WRITE "${path}" "${source}")
endif()
