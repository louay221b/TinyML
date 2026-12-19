idf_component_register(SRCS "main.cpp"
    INCLUDE_DIRS "." "../../firmware/P_UrgSync_Benchmark"
    REQUIRES esp_driver_uart esp_timer esp_system)
target_compile_options(${COMPONENT_LIB} PRIVATE -ffp-contract=off -fno-fast-math)
