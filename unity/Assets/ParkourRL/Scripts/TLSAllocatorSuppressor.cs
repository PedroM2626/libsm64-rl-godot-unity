using UnityEngine;

namespace ParkourRL
{
    /// <summary>
    /// Hides Unity's temporary-allocator leak diagnostics ("TLS Allocator ALLOC_TEMP_TLS" and
    /// related lines), which flood the console while training with libsm64 Marios.
    /// It only filters the log output; it does not change any allocation.
    /// </summary>
    public static class TLSAllocatorSuppressor
    {
        // Log handler that drops the noise before it reaches the console
        private class SuppressiveLogHandler : ILogHandler
        {
            private readonly ILogHandler defaultHandler;

            public SuppressiveLogHandler(ILogHandler defaultHandler)
            {
                this.defaultHandler = defaultHandler;
            }

            public void LogFormat(LogType logType, Object context, string format, params object[] args)
            {
                // Only messages about the temporary allocator are dropped
                if (logType == LogType.Warning || logType == LogType.Error || logType == LogType.Log)
                {
                    string message = (args != null && args.Length > 0) 
                        ? string.Format(format, args) 
                        : format;
                    
                    if (IsTLSAllocatorNoise(message))
                        return;
                }

                defaultHandler.LogFormat(logType, context, format, args);
            }

            public void LogException(System.Exception exception, Object context)
            {
                defaultHandler.LogException(exception, context);
            }

            private static bool IsTLSAllocatorNoise(string message)
            {
                if (message == null) return false;
                
                // The temporary allocator messages
                if (message.Contains("TLS Allocator ALLOC_TEMP_TLS"))
                    return true;
                if (message.Contains("ALLOC_TEMP_MAIN has unfreed allocations"))
                    return true;
                if (message.Contains("diag-temp-memory-leak-validation"))
                    return true;
                // The individual "Allocation of X bytes at" lines
                if (message.Contains("Allocation of") && message.Contains("bytes at"))
                    return true;
                    
                return false;
            }
        }

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.BeforeSceneLoad)]
        private static void Install()
        {
            Debug.unityLogger.logHandler = new SuppressiveLogHandler(Debug.unityLogger.logHandler);
            Debug.Log("[TLSAllocatorSuppressor] Temporary-allocator leak messages are hidden from the console.");
        }
    }
}
