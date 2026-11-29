// Calm, distraction-free ambient studio canvas (zero 3D WebGL overhead)
export default function LoadingScreen() {
  return (
    <div
      aria-hidden="true"
      className="fixed inset-0 z-0 pointer-events-none select-none overflow-hidden bg-[#07090b]"
    >
      {/* Subtle, balanced ambient illumination with whisper-quiet depth */}
      <div
        className="absolute inset-0"
        style={{
          background:
            "radial-gradient(65% 55% at 18% 24%, rgba(45, 212, 191, 0.05) 0%, transparent 72%), radial-gradient(55% 50% at 82% 76%, rgba(245, 158, 11, 0.03) 0%, transparent 72%), linear-gradient(180deg, #07090b 0%, #090c10 100%)",
        }}
      />
    </div>
  );
}
