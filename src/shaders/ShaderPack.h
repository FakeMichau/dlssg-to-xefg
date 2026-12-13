// The generated headers keep their SPIR-V packed: every SPIR-V blob is a zero-filled array (no bytes in the dll), and
// the header has one pack of all of those arrays' bytes, one after another. ShaderPack::Unpack fills the arrays, so
// their addresses and sizes are those of plain arrays. The packing is a plain LZ (build.py's lz_pack): repeated byte
// runs become a length and a distance, every other byte stays as it is, so the packs read like the data they hold
// and nothing in the dll's code is packed. DXIL isn't packed
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>

namespace ShaderPack
{
	// Decodes build.py's lz_pack stream of exactly outSize bytes. False if the stream is broken or doesn't end with the
	// output
	inline bool LzDecode(const uint8_t* in, size_t inSize, uint8_t* out, size_t outSize)
	{
		const uint8_t* end = in + inSize;
		size_t at = 0;

		// 7 bits per byte, lowest first, the last byte below 128
		auto count = [&](size_t& value)
			{
				value = 0;
				for (uint32_t shift = 0; in != end && shift < 35; shift += 7)
				{
					const uint8_t byte = *in++;
					value |= size_t(byte & 127) << shift;
					if (byte < 128)
						return true;
				}
				return false;
			};

		for (;;)
		{
			size_t literals, length;
			if (!count(literals) || literals > outSize - at || literals > size_t(end - in))
				return false;

			memcpy(out + at, in, literals);
			in += literals;
			at += literals;

			if (!count(length))
				return false;
			if (!length)
				return at == outSize && in == end;

			size_t distance;
			if (!count(distance) || !distance || distance > at || length > outSize - at)
				return false;

			// Byte by byte: a match may run into the bytes it writes
			for (; length; length--, at++)
				out[at] = out[at - distance];
		}
	}

	struct Entry
	{
		uint8_t* data;
		size_t size;
	};

	// A header's arrays and their compressed bytes. Every pack of the headers the dll includes is in the list
	struct Pack
	{
		const uint8_t* packed;
		size_t packedSize;
		const Entry* entries;
		size_t count;
		const Pack* next;

		Pack(const uint8_t* packed, size_t packedSize, const Entry* entries, size_t count);
	};

	inline const Pack* packs = nullptr;

	inline Pack::Pack(const uint8_t* packed, size_t packedSize, const Entry* entries, size_t count)
		: packed(packed), packedSize(packedSize), entries(entries), count(count), next(packs)
	{
		packs = this;
	}

	// Fills every pack's arrays, the first time it's called. Nothing may read a blob before that. False if a pack
	// didn't decode, which leaves its arrays zero
	inline bool Unpack()
	{
		static bool ok = true;
		static std::once_flag once;

		std::call_once(once, []
			{
				for (const Pack* pack = packs; pack; pack = pack->next)
				{
					size_t total = 0;
					for (size_t i = 0; i < pack->count; i++)
						total += pack->entries[i].size;

					// Matches reach back across the arrays, so the pack decodes in one piece
					auto bytes = std::make_unique<uint8_t[]>(total);
					if (!LzDecode(pack->packed, pack->packedSize, bytes.get(), total))
					{
						ok = false;
						continue;
					}

					size_t at = 0;
					for (size_t i = 0; i < pack->count; i++)
					{
						memcpy(pack->entries[i].data, bytes.get() + at, pack->entries[i].size);
						at += pack->entries[i].size;
					}
				}
			});

		return ok;
	}
} // namespace ShaderPack
