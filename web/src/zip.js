const EOCD_SIG = 0x06054b50;
const CD_HEADER_SIG = 0x02014b50;
const LOCAL_HEADER_SIG = 0x04034b50;

/**
 * Extract the first `.onnx` entry from a ZIP archive using Web Streams `DecompressionStream`.
 * Supports method 0 (stored) and method 8 (deflate-raw), and parses EOCD + Central Directory
 * so entries with data descriptors (unknown local header sizes) are handled cleanly.
 *
 * @param {Uint8Array | ArrayBuffer} input
 * @returns {Promise<Uint8Array>}
 */
export async function extractOnnxFromZip(input) {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

  // Locate End of Central Directory (min 22 bytes, max 65535-byte comment)
  const minOffset = Math.max(0, bytes.length - 22 - 65535);
  let eocdOffset = -1;
  for (let i = bytes.length - 22; i >= minOffset; i--) {
    if (view.getUint32(i, true) === EOCD_SIG) {
      const commentLen = view.getUint16(i + 20, true);
      if (i + 22 + commentLen === bytes.length) {
        eocdOffset = i;
        break;
      }
    }
  }
  if (eocdOffset === -1) {
    throw new Error("Invalid ZIP archive: End of Central Directory not found");
  }

  const totalEntries = view.getUint16(eocdOffset + 10, true);
  const cdSize = view.getUint32(eocdOffset + 12, true);
  const cdOffset = view.getUint32(eocdOffset + 16, true);

  if (cdOffset + cdSize > eocdOffset) {
    throw new Error("Invalid ZIP archive: Central Directory out of bounds");
  }

  const decoder = new TextDecoder();
  let pos = cdOffset;

  for (let entryIdx = 0; entryIdx < totalEntries && pos < cdOffset + cdSize; entryIdx++) {
    if (view.getUint32(pos, true) !== CD_HEADER_SIG) {
      throw new Error("Invalid ZIP archive: bad Central Directory header");
    }

    const compressionMethod = view.getUint16(pos + 10, true);
    const compressedSize = view.getUint32(pos + 20, true);
    const fileNameLen = view.getUint16(pos + 28, true);
    const extraLen = view.getUint16(pos + 30, true);
    const commentLen = view.getUint16(pos + 32, true);
    const localHeaderOffset = view.getUint32(pos + 42, true);

    const fileName = decoder.decode(bytes.subarray(pos + 46, pos + 46 + fileNameLen));
    pos += 46 + fileNameLen + extraLen + commentLen;

    if (fileName.endsWith("/") || !fileName.toLowerCase().endsWith(".onnx")) {
      continue;
    }

    if (view.getUint32(localHeaderOffset, true) !== LOCAL_HEADER_SIG) {
      throw new Error(`Invalid ZIP archive: bad local header for ${fileName}`);
    }

    const lfhNameLen = view.getUint16(localHeaderOffset + 26, true);
    const lfhExtraLen = view.getUint16(localHeaderOffset + 28, true);
    const dataOffset = localHeaderOffset + 30 + lfhNameLen + lfhExtraLen;
    const compressedData = bytes.subarray(dataOffset, dataOffset + compressedSize);

    if (compressionMethod === 0) {
      return compressedData.slice();
    }

    if (compressionMethod === 8) {
      const ds = new DecompressionStream("deflate-raw");
      const writer = ds.writable.getWriter();
      const writePromise = writer.write(compressedData).then(() => writer.close());
      const outBuf = await new Response(ds.readable).arrayBuffer();
      await writePromise;
      return new Uint8Array(outBuf);
    }

    throw new Error(`Unsupported ZIP compression method ${compressionMethod} for ${fileName}`);
  }

  throw new Error("No .onnx entry found in ZIP archive");
}
