// Copies FRANKA_STATE_ESTIMATE to C3_STATE_ESTIMATE at a given rate in simulated
// time, so that C3 runs at the rate of the paper (80 Hz) on any computer.
//
// Usage: state_relay <rate in Hz, 0 for every message>
#include <cstdint>
#include <iostream>
#include <string>

#include <lcm/lcm-cpp.hpp>

#include "dairlib/lcmt_robot_output.hpp"

class Relay {
 public:
  Relay(lcm::LCM* lcm, double rate)
      : lcm_(lcm), period_(rate > 0 ? static_cast<int64_t>(1e6 / rate) : 0) {}

  void Handle(const lcm::ReceiveBuffer* buffer, const std::string&,
              const dairlib::lcmt_robot_output* message) {
    if (message->utime < next_) return;
    next_ += period_;
    if (next_ <= message->utime) next_ = message->utime + (period_ > 0);
    lcm_->publish("C3_STATE_ESTIMATE", buffer->data, buffer->data_size);
  }

 private:
  lcm::LCM* lcm_;
  int64_t period_;
  int64_t next_ = 0;
};

int main(int argc, char* argv[]) {
  if (argc != 2) {
    std::cerr << "usage: state_relay <rate in Hz>" << std::endl;
    return 1;
  }
  lcm::LCM lcm;
  if (!lcm.good()) return 1;
  Relay relay(&lcm, std::stod(argv[1]));
  lcm.subscribe("FRANKA_STATE_ESTIMATE", &Relay::Handle, &relay);
  while (lcm.handle() == 0) {
  }
  return 0;
}
