/* Optional activity-profiler hook. Unresolved in ordinary/timed runs. */
#ifndef __profile_scope_h__
#define __profile_scope_h__

extern "C" void sgseek_profile_range(const char*, int) __attribute__((weak));

class ProfileScope {
public:
    explicit ProfileScope(const char* name): name_(name) {
        if(sgseek_profile_range) sgseek_profile_range(name_, 1);
    }
    ~ProfileScope() { End(); }
    void End() {
        if(name_ && sgseek_profile_range) sgseek_profile_range(name_, 0);
        name_ = nullptr;
    }
    ProfileScope(const ProfileScope&) = delete;
    ProfileScope& operator=(const ProfileScope&) = delete;
private:
    const char* name_;
};
#endif
