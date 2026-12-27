#include "Timing.h"
#include "Log.h"
#include "SpeedTest.h"

#include <Windows.h>

#include <atomic>
#include <deque>
#include <mutex>
#include <numeric>
#include <utility>

namespace
{
	// Real frames the tab's line covers
	constexpr size_t Window = 60;
	constexpr ULONGLONG TabIdleMs = 2000;

	std::mutex mutex;
	std::atomic<ULONGLONG> tabDrawnAt = 0;
	uint64_t currentFrame = 0;

	// The real frame whose evaluations are coming in
	uint64_t openFrame = 0;
	float openMs = 0.0f;
	uint32_t openIntervals = 0;
	uint32_t openEvaluations = 0;

	std::deque<float> window; // GPU ms per real frame
	uint32_t generated = 0;   // evaluations of the real frame that came in last
} // namespace

bool Timing::Wanted() { return SpeedTest::Running() || GetTickCount64() - tabDrawnAt < TabIdleMs; }

void Timing::TabDrawn() { tabDrawnAt = GetTickCount64(); }

void Timing::RealFrame()
{
	std::scoped_lock lock(mutex);
	currentFrame++;
}

uint64_t Timing::CurrentFrame()
{
	std::scoped_lock lock(mutex);
	return currentFrame;
}

void Timing::Add(uint64_t frame, float ms, bool evaluation)
{
	std::scoped_lock lock(mutex);
	if (openIntervals && frame != openFrame)
	{
		// All of the open real frame is in
		if (!SpeedTest::Timed(openFrame, openMs, openIntervals) && openEvaluations)
		{
			window.push_back(openMs);
			if (window.size() > Window)
				window.pop_front();
			generated = openEvaluations;
		}
		openMs = 0.0f;
		openIntervals = openEvaluations = 0;
	}

	openFrame = frame;
	openMs += ms;
	openIntervals++;
	openEvaluations += evaluation;
}

Timing::Times Timing::Get()
{
	std::scoped_lock lock(mutex);
	if (window.empty() || !generated)
		return {};

	const float perReal = std::accumulate(window.begin(), window.end(), 0.0f) / float(window.size());
	return { perReal / float(generated), perReal, generated };
}

bool GpuTimer::Create(ID3D12Device* device)
{
	// Any direct queue of the device has the frequency of the one the game's list runs on
	Microsoft::WRL::ComPtr<ID3D12CommandQueue> queue;
	const D3D12_COMMAND_QUEUE_DESC queueDesc{ D3D12_COMMAND_LIST_TYPE_DIRECT };
	const D3D12_QUERY_HEAP_DESC heapDesc{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Slots * 2 };
	const D3D12_HEAP_PROPERTIES heapProperties{ D3D12_HEAP_TYPE_READBACK };
	const D3D12_RESOURCE_DESC bufferDesc{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, Slots * 2 * sizeof(uint64_t), 1, 1, 1,
		DXGI_FORMAT_UNKNOWN, { 1, 0 }, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE };

	if (FAILED(device->CreateCommandQueue(&queueDesc, IID_PPV_ARGS(&queue))) ||
		FAILED(queue->GetTimestampFrequency(&frequency)) || !frequency ||
		FAILED(device->CreateQueryHeap(&heapDesc, IID_PPV_ARGS(&heap))) ||
		FAILED(device->CreateCommittedResource(&heapProperties, D3D12_HEAP_FLAG_NONE, &bufferDesc,
			D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&readback))))
	{
		Log::Warn("Timing: no timestamp queries on this device, GPU times aren't measured");
		heap.Reset();
		return false;
	}

	return true;
}

uint32_t GpuTimer::Begin(ID3D12Device* device, ID3D12GraphicsCommandList* list, bool evaluation)
{
	if (failed || !Timing::Wanted())
		return None;

	if (!heap && !Create(device))
	{
		failed = true;
		return None;
	}

	// The slot's last use is Slots lists old
	const uint32_t index = std::exchange(next, (next + 1) % Slots);
	auto& slot = slots[index];
	if (slot.pending)
	{
		slot.pending = false;
		const D3D12_RANGE range{ index * 2 * sizeof(uint64_t), (index + 1) * 2 * sizeof(uint64_t) };
		uint64_t* ticks = nullptr;
		if (SUCCEEDED(readback->Map(0, &range, reinterpret_cast<void**>(&ticks))))
		{
			const uint64_t begin = ticks[index * 2], end = ticks[index * 2 + 1];
			const D3D12_RANGE nothing{};
			readback->Unmap(0, &nothing);

			// A list that was never executed leaves what was there before
			const float ms = float(double(end - begin) * 1000.0 / double(frequency));
			if (begin && end > begin && ms < 1000.0f)
				Timing::Add(slot.frame, ms, slot.evaluation);
		}
	}

	list->EndQuery(heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, index * 2);
	slot.frame = Timing::CurrentFrame();
	slot.evaluation = evaluation;
	return index;
}

void GpuTimer::End(ID3D12GraphicsCommandList* list, uint32_t slot)
{
	if (slot == None)
		return;

	list->EndQuery(heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, slot * 2 + 1);
	list->ResolveQueryData(heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, slot * 2, 2, readback.Get(), slot * 2 * sizeof(uint64_t));
	slots[slot].pending = true;
}

void GpuProgress::Record(ID3D12Device* recordingDevice, ID3D12GraphicsCommandList* list)
{
	Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList2> list2;
	if (failed || FAILED(list->QueryInterface(IID_PPV_ARGS(&list2))))
		return;

	if (!finished)
	{
		failed = true;

		const D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_READBACK };
		const D3D12_RESOURCE_DESC desc{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, sizeof(uint32_t), 1, 1, 1,
			DXGI_FORMAT_UNKNOWN, { 1, 0 }, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE };
		D3D12_FEATURE_DATA_D3D12_OPTIONS3 options{};
		void* mapped = nullptr;

		if (FAILED(recordingDevice->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS3, &options, sizeof(options))) ||
			!(options.WriteBufferImmediateSupportFlags & (1 << list->GetType())) ||
			FAILED(recordingDevice->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
				D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&readback))) ||
			FAILED(readback->Map(0, nullptr, &mapped)))
		{
			Log::Info("The GPU's progress can't be read back, what it may still use is kept for a number of evaluations");
			return;
		}

		device = recordingDevice;
		failed = false;
		finished = static_cast<const volatile uint32_t*>(mapped);
	}

	// Out: once all work before it is done
	const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER write{ readback->GetGPUVirtualAddress(), ++recorded };
	const auto mode = D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT;
	list2->WriteBufferImmediate(1, &write, &mode);
}

bool GpuProgress::Passed(uint32_t evaluation) const
{
	const auto value = finished.load();
	return !value || int32_t(*value - evaluation) >= 0 || device->GetDeviceRemovedReason() != S_OK;
}

std::function<bool()> GpuProgress::Reached(bool current)
{
	return [self = shared_from_this(), evaluation = recorded + (current ? 1 : 0)] { return self->Passed(evaluation); };
}
