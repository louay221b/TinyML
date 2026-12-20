#include "sdkconfig.h"
#include "esp_err.h"
#include "esp_system.h"
#include "esp_idf_version.h"
#include "esp_timer.h"
#include "driver/uart.h"
#include "freertos/FreeRTOS.h"
#include "protocol.h"

namespace {
constexpr uart_port_t port=UART_NUM_0;
struct EspPlatform {
    void write(const char* d,size_t n){uart_write_bytes(port,d,n);}
    int64_t now_us() const{return esp_timer_get_time();}
    unsigned free_heap() const{return esp_get_free_heap_size();}
    unsigned min_free_heap() const{return esp_get_minimum_free_heap_size();}
    unsigned cpu_mhz() const{return CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ;}
    const char* version() const{return esp_get_idf_version();}
};
EspPlatform p;
v8::Protocol<EspPlatform> protocol(p);
}
extern "C" void app_main(void) {
    uart_config_t cfg{};
    cfg.baud_rate=460800;cfg.data_bits=UART_DATA_8_BITS;cfg.parity=UART_PARITY_DISABLE;
    cfg.stop_bits=UART_STOP_BITS_1;cfg.flow_ctrl=UART_HW_FLOWCTRL_DISABLE;cfg.source_clk=UART_SCLK_APB;
    ESP_ERROR_CHECK(uart_param_config(port,&cfg));
    ESP_ERROR_CHECK(uart_driver_install(port,4096,0,0,nullptr,0));
    for(;;){
        uint8_t first;
        if(uart_read_bytes(port,&first,1,portMAX_DELAY)!=1)continue;
        protocol.feed(char(first));
        uint8_t buf[256];size_t buffered=0;
        ESP_ERROR_CHECK(uart_get_buffered_data_len(port,&buffered));
        if(buffered){
            size_t take=buffered<sizeof(buf)?buffered:sizeof(buf);
            int n=uart_read_bytes(port,buf,take,0);
            for(int i=0;i<n;i++)protocol.feed(char(buf[i]));
        }
    }
}
