"""Compile the exact generated teaching body against a fake DM driver, no hardware."""
import os
from pathlib import Path
import subprocess
import tempfile
from flash_native import edits
from build_diagnostics import before, after

os.chdir(Path(__file__).resolve().parent / ".deps/karma")
files = edits()
src = files[Path("native/pi_control/src/pi_device.cpp")].replace(before, after)
body = src.split("ReturnCode Device::apply_teaching_torques",1)[1].split("\n}",1)[0]
dm = files[Path("native/pi_control/src/pi_servo_dm.cpp")]
motor = dm.split("ReturnCode ServoDm::flash_teach",1)[1].split("\n}",1)[0]
cpp = r"""
#include <cassert>
#include <vector>
#include <string>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <unistd.h>
#define PI_WARN(...)
#define PI_ERROR(...)
#define PI_INFO(...)
enum class ReturnCode {SUCCESS, BUSY, INVALID_PARAM, HARDWARE_FAULT, NOT_INITIALIZED};
float clipping(float t,float l,float h){return std::clamp(t,l,h);}
struct Driver {
    float kd=0,tau=0;
    int count=0;
    ReturnCode send_command(void*,float kp,float d,float q,float v,float t){
        assert(kp==0 && q==0 && v==0);
        kd=d; tau=t; count++; return ReturnCode::SUCCESS;
    }
};
struct Servo {
    Driver driver;
    Driver *p_driver_can_=&driver;
    struct Range {float torq_min_=-5, torq_max_=5;} range;
    Range *p_joint_=&range;
    bool hot=false;
    ReturnCode reject_if_thermal_fault_latched(){return hot?ReturnCode::HARDWARE_FAULT:ReturnCode::SUCCESS;}
    ReturnCode flash_teach""" + motor + r"""
    }
};
struct Joint {
    Servo servo;
    std::vector<Servo*> servos{&servo};
    float velocity=0;
    int age=1;
    float get_vel_rad_sec(){return velocity;}
    int get_frame_age_ms(){return age;}
    int get_servo_num(){return 1;}
    auto& get_servos(){return servos;}
    float get_pos_rad_relative(){return 0;}
    float get_pos_min_relative(){return -1;}
    float get_pos_max_relative(){return 1;}
    float get_dir_invert(){return 1;}
    ReturnCode apply_torque(float){abort();}
};
struct Config {float velocity_limit=.5; float torque(float){return 0;}};
struct Device {
    std::string model_="Yam", id_="01";
    int dof_=6;
    bool teaching_active_=true;
    std::vector<Config> teaching_joints_{6};
    Joint joints[6];
    Joint* teaching_joint(int i){return joints+i;}
    std::chrono::steady_clock::time_point teaching_renewed_=std::chrono::steady_clock::now();
    ReturnCode runtime_hold(){teaching_active_=false;return ReturnCode::SUCCESS;}
    ReturnCode apply""" + body + r"""
    }
};
int main(){
    setenv("YAM_FLASH_TEACH_V1","right-yam-v1",1);
    Device arm;
    arm.apply({1,1,1,1,1,1});
    float factors[]={1,1.1f,1.1f,1.2f,1,1}, kd[]={.1f,.1f,.1f,.3f,.05f,.05f};
    for(int i=0;i<6;i++){
        auto& d=arm.joints[i].servo.driver;
        assert(d.count==1 && d.tau==factors[i] && d.kd==kd[i]);
    }
    arm.apply({100,0,0,0,0,0});
    assert(arm.joints[0].servo.driver.tau==5);
    arm.joints[3].velocity=.666666f;
    arm.apply({1,1,1,1,1,1});
    assert(!arm.teaching_active_ && arm.joints[0].servo.driver.count==2);
    Device grip;
    grip.model_="E_Yam"; grip.dof_=1; grip.teaching_joints_.resize(1);
    grip.apply({1});
    auto& out=grip.joints[0].servo.driver;
    assert(out.count==1 && out.tau==0 && out.kd==0);
    grip.joints[0].velocity=.681318f;
    grip.apply({0});
    assert(!grip.teaching_active_ && out.count==1);
    Device stale;
    stale.joints[0].age=101;
    stale.apply({1,1,1,1,1,1});
    assert(!stale.teaching_active_);
    Device hot;
    hot.joints[0].servo.hot=true;
    hot.apply({1,1,1,1,1,1});
    assert(!hot.teaching_active_ && !hot.joints[0].servo.driver.count);
}
"""
with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp)/"check"
    subprocess.run(["c++","-std=c++17","-x","c++","-","-o",str(out)],input=cpp,text=True,check=True)
    subprocess.run([str(out)],check=True)
print("PASS: DM frames, scaling, zero gripper gains, clipping, thermal fault, feedback age and both velocity trips")
