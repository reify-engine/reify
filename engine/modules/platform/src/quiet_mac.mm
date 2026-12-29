// engine/modules/platform/src/quiet_mac.mm — Promoted macOS AppKit helpers & precise scroll-wheel hook.
#import <AppKit/AppKit.h>
#import <objc/runtime.h>

namespace {

thread_local bool gCocoaWheelHookActive  = false;
thread_local bool gCocoaWheelHookPrecise = false;
IMP               gOrigScrollWheelImp    = nullptr;

void aePlatformScrollWheel(id self, SEL _cmd, NSEvent* theEvent) {
    const bool prevActive  = gCocoaWheelHookActive;
    const bool prevPrecise = gCocoaWheelHookPrecise;
    gCocoaWheelHookActive  = true;
    gCocoaWheelHookPrecise = (theEvent != nil && [theEvent hasPreciseScrollingDeltas] == YES);
    if (gOrigScrollWheelImp != nullptr) {
        using Fn = void (*)(id, SEL, NSEvent*);
        reinterpret_cast<Fn>(gOrigScrollWheelImp)(self, _cmd, theEvent);
    }
    gCocoaWheelHookActive  = prevActive;
    gCocoaWheelHookPrecise = prevPrecise;
}

} // namespace

@interface AePlatformOpened : NSObject
@end
@implementation AePlatformOpened
- (void)opened:(NSAppleEventDescriptor*)e reply:(NSAppleEventDescriptor*)r {
    (void)e;
    (void)r;
    [NSNotificationCenter.defaultCenter postNotificationName:NSApplicationDidFinishLaunchingNotification object:NSApp];
}
@end

namespace ae::platform {

void noDocuments() {
    static AePlatformOpened* o = [AePlatformOpened new];
    [NSAppleEventManager.sharedAppleEventManager
        setEventHandler:o
            andSelector:@selector(opened:reply:)
          forEventClass:kCoreEventClass
             andEventID:kAEOpenApplication];
}

void quietApp() {
    [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
}

void quietWindow(void* p) {
    if (!p) return;
    NSWindow* w = (__bridge NSWindow*)p;
    w.ignoresMouseEvents = YES;
    [w orderFrontRegardless];
}

void installCocoaWheelHook(void* p) {
    if (!p) return;
    NSWindow* w = (__bridge NSWindow*)p;
    NSView* view = w.contentView;
    if (!view) return;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        Class viewClass = [view class];
        SEL sel = @selector(scrollWheel:);
        Method m = class_getInstanceMethod(viewClass, sel);
        if (m != nullptr) {
            gOrigScrollWheelImp = method_setImplementation(m, reinterpret_cast<IMP>(aePlatformScrollWheel));
        }
    });
}

bool currentCocoaWheelPrecise(bool& outPrecise) noexcept {
    if (gCocoaWheelHookActive) {
        outPrecise = gCocoaWheelHookPrecise;
        return true;
    }
    return false;
}

int frontApp() {
    @autoreleasepool {
        return NSWorkspace.sharedWorkspace.frontmostApplication.processIdentifier;
    }
}

bool inFront() {
    return frontApp() == NSProcessInfo.processInfo.processIdentifier;
}

} // namespace ae::platform
