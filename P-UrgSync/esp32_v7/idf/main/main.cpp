#include "sdkconfig.h"
#include "esp_err.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "esp_idf_version.h"
#include "driver/uart.h"
#include "freertos/FreeRTOS.h"
#include "protocol.h"

namespace {
constexpr uart_port_t port = UART_NUM_0;  // CP210x bridge on the ESP32 board

struct EspPlatform {
    void write(const char *data, size_t size) {
        uart_write_bytes(port, data, size);
    }
    int64_t now_us() const { return esp_timer_get_time(); }
    unsigned free_heap() const { return esp_get_free_heap_size(); }
    unsigned min_free_heap() const { return esp_get_minimum_free_heap_size(); }
    // PM disabled by sdkconfig.defaults; report the configured fixed clock.
    unsigned cpu_mhz() const { return CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ; }
    const char *version() const { return esp_get_idf_version(); }
};
EspPlatform platform;
purg::Protocol<EspPlatform> protocol(platform);
}

extern "C" void app_main(void) {
    uart_config_t config{};
    config.baud_rate = 115200;
    config.data_bits = UART_DATA_8_BITS;
    config.parity = UART_PARITY_DISABLE;
    config.stop_bits = UART_STOP_BITS_1;
    config.flow_ctrl = UART_HW_FLOWCTRL_DISABLE;
    config.source_clk = UART_SCLK_APB;
    ESP_ERROR_CHECK(uart_param_config(port, &config));
    // Retain the default console UART0 pin routing (GPIO1/GPIO3 on ESP32).
    ESP_ERROR_CHECK(uart_driver_install(port, 2048, 0, 0, nullptr, 0));
    protocol.ready();
    for (;;) {
        uint8_t ch;
        if (uart_read_bytes(port, &ch, 1, portMAX_DELAY) == 1)
            protocol.feed(static_cast<char>(ch));
    }
}
