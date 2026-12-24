//! What is left of the console's graphics driver (`libSceGnmDriver`). The game's graphics calls are answered a floor higher, where its engine makes them (`native::calls`); of the
//! driver itself it asks five small things, at its start and at a frame's end. All else it could ask for is said in the log if it ever does, and nothing comes of it.

use crate::hle::Registry;
use crate::{fixed, reg, sysv};

const ERR_INVALID: i32 = 0x8026_0001u32 as i32;
/// What a console sold in shops answers where a developer's would help.
const ERR_FAILURE: i32 = 0x8D00_0001u32 as i32;

sysv! {
    /// The queue's number: the engine keeps it for its calls, which don't come here.
    fn sceGnmMapComputeQueue(pipe: u32, queue: u32, base: u64, size_dw: u32, rptr: u64) -> i32 {
        if pipe > 6 || queue > 7 || base == 0 || !size_dw.is_power_of_two() { return ERR_INVALID; }
        (pipe * 8 + queue + 1) as i32
    }
    /// (An address nothing is read from: no program of the game's tessellates.)
    fn sceGnmGetTheTessellationFactorRingBufferBaseAddress() -> u64 { 0xFF_0000_0000 }
    fn sceGnmSubmitDone() -> i32 { 0 }
}

fixed! {
    sceGnmRegisterOwner => ERR_FAILURE,
    sceGnmRegisterResource => ERR_FAILURE,
    sceGnmRegisterGdsResource => ERR_FAILURE,
    sceGnmUnregisterResource => ERR_FAILURE,
    sceGnmUnregisterOwnerAndResources => ERR_FAILURE,
    sceGnmUnregisterAllResourcesForOwner => ERR_FAILURE,
    sceGnmSetResourceRegistrationUserMemory => ERR_FAILURE,
    sceGnmQueryResourceRegistrationUserMemoryRequirements => ERR_FAILURE,
    sceGnmSetResourceUserData => ERR_FAILURE,
    sceGnmFindResourcesPublic => ERR_FAILURE,
    sceGnmGetOwnerName => ERR_FAILURE,
    sceGnmGetResourceName => ERR_FAILURE,
    sceGnmGetResourceType => ERR_FAILURE,
    sceGnmGetResourceUserData => ERR_FAILURE,
    sceGnmGetResourceShaderGuid => ERR_FAILURE,
    sceGnmGetResourceBaseAddressAndSizeInBytes => ERR_FAILURE,
    sceGnmGetPhysicalCounterFromVirtualized => ERR_FAILURE,
    sceGnmAreSubmitsAllowed => 1,
    sceGnmFlushGarlic => 0,
    sceGnmValidateCommandBuffers => 0,
    sceGnmDebugHardwareStatus => 0,
    sceGnmUnmapComputeQueue => 0,
    sceGnmSetupMipStatsReport => 0,
    sceGnmDisableMipStatsReport => 0,
    sceGnmRequestMipStatsReportAndReset => 0,
    sceGnmSetGsRingSizes => 0,
    sceGnmSetWaveLimitMultipliers => 0,
    sceGnmIsUserPaEnabled => 0,
    sceGnmDriverCaptureInProgress => 0,
    sceGnmDriverTraceInProgress => 0,
    sceGnmDriverTriggerCapture => 0,
    sceGnmGetGpuBlockStatus => 0,
    sceGnmGetGpuInfoStatus => 0,
    sceGnmGetLastWaitedAddress => 0,
    sceGnmGetNumTcaUnits => 0,
    sceGnmGetProtectionFaultTimeStamp => 0,
    sceGnmGetShaderProgramBaseAddress => 0,
    sceGnmGetShaderStatus => 0,
    sceGnmGetOffChipTessellationBufferSize => 0x80_0000,
    sceRazorIsLoaded => 0,
    sceRazorCaptureImmediate => 0,
    sceRazorCaptureCommandBuffersOnlyImmediate => 0,
    sceRazorCaptureSinceLastFlip => 0,
    sceRazorCaptureCommandBuffersOnlySinceLastFlip => 0,
}

/// Functions that wrote the console's commands or sent them to its card.
macro_rules! gone {
    ($r:ident: $($name:ident)*) => { $({
        extern "sysv64" fn asked() -> i64 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| crate::error!("the game asked the console's graphics driver for {}: nothing comes of it", stringify!($name)));
            0
        }
        $r.func("libSceGnmDriver", stringify!($name), asked as *const () as usize as u64);
    })* };
}

pub fn register(r: &mut Registry) {
    reg!(r, "libSceGnmDriver", [
        sceGnmMapComputeQueue, sceGnmGetTheTessellationFactorRingBufferBaseAddress, sceGnmSubmitDone,
        sceGnmRegisterOwner, sceGnmRegisterResource, sceGnmRegisterGdsResource, sceGnmUnregisterResource,
        sceGnmUnregisterOwnerAndResources, sceGnmUnregisterAllResourcesForOwner, sceGnmSetResourceRegistrationUserMemory,
        sceGnmQueryResourceRegistrationUserMemoryRequirements, sceGnmSetResourceUserData, sceGnmFindResourcesPublic,
        sceGnmGetOwnerName, sceGnmGetResourceName, sceGnmGetResourceType, sceGnmGetResourceUserData,
        sceGnmGetResourceShaderGuid, sceGnmGetResourceBaseAddressAndSizeInBytes, sceGnmGetPhysicalCounterFromVirtualized,
        sceGnmAreSubmitsAllowed, sceGnmFlushGarlic, sceGnmValidateCommandBuffers, sceGnmDebugHardwareStatus,
        sceGnmUnmapComputeQueue, sceGnmSetupMipStatsReport, sceGnmDisableMipStatsReport, sceGnmRequestMipStatsReportAndReset,
        sceGnmSetGsRingSizes, sceGnmSetWaveLimitMultipliers, sceGnmIsUserPaEnabled, sceGnmDriverCaptureInProgress,
        sceGnmDriverTraceInProgress, sceGnmDriverTriggerCapture, sceGnmGetGpuBlockStatus, sceGnmGetGpuInfoStatus,
        sceGnmGetLastWaitedAddress, sceGnmGetNumTcaUnits, sceGnmGetProtectionFaultTimeStamp, sceGnmGetShaderProgramBaseAddress,
        sceGnmGetShaderStatus, sceGnmGetOffChipTessellationBufferSize, sceRazorIsLoaded, sceRazorCaptureImmediate,
        sceRazorCaptureCommandBuffersOnlyImmediate, sceRazorCaptureSinceLastFlip, sceRazorCaptureCommandBuffersOnlySinceLastFlip,
    ]);
    gone!(r: sceGnmDrawInitDefaultHardwareState200 sceGnmDrawInitDefaultHardwareState350 sceGnmDrawInitToDefaultContextState400 sceGnmDispatchInitDefaultHardwareState
        sceGnmSetVsShader sceGnmUpdateVsShader sceGnmSetPsShader sceGnmUpdatePsShader sceGnmSetPsShader350 sceGnmUpdatePsShader350 sceGnmSetCsShader sceGnmSetCsShaderWithModifier
        sceGnmSetEsShader sceGnmSetLsShader sceGnmSetHsShader sceGnmUpdateHsShader sceGnmSetGsShader sceGnmUpdateGsShader sceGnmSetEmbeddedVsShader sceGnmSetEmbeddedPsShader
        sceGnmSetVgtControl sceGnmResetVgtControl sceGnmDrawIndex sceGnmDrawIndexAuto sceGnmDrawIndexOffset sceGnmDrawIndexIndirect sceGnmDrawIndirect
        sceGnmDrawIndexIndirectCountMulti sceGnmDispatchDirect sceGnmDispatchIndirect sceGnmDispatchIndirectOnMec sceGnmComputeWaitOnAddress sceGnmComputeWaitSemaphore
        sceGnmInsertPushMarker sceGnmInsertPushColorMarker sceGnmInsertPopMarker sceGnmInsertSetMarker sceGnmInsertSetColorMarker sceGnmInsertWaitFlipDone
        sceGnmInsertDingDongMarker sceGnmInsertThreadTraceMarker sceGnmSubmitCommandBuffers sceGnmSubmitAndFlipCommandBuffers sceGnmSubmitCommandBuffersForWorkload
        sceGnmSubmitAndFlipCommandBuffersForWorkload sceGnmCreateWorkloadStream sceGnmDestroyWorkloadStream sceGnmBeginWorkload sceGnmEndWorkload sceGnmMapComputeQueueWithPriority
        sceGnmDingDong sceGnmDingDongForWorkload sceGnmAddEqEvent sceGnmDeleteEqEvent sceGnmGetEqEventType sceGnmGetEqTimeStamp sceGnmLogicalCuMaskToPhysicalCuMask
        sceGnmLogicalCuIndexToPhysicalCuIndex sceGnmLogicalTcaUnitToPhysical);
}
