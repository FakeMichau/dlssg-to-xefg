// Whether a pixel of a shown frame has interface: it isn't as in the image without. Not for what rounding makes differ, nor
// for the blackest, a game may put in the screen's black after that image (as Valarck's fork found)
bool Apart(float3 shown, float3 bare)
{
	const float3 differs = abs(max(shown, 0.012) - max(bare, 0.012));
	return max(max(differs.x, differs.y), differs.z) > 0.004;
}

// The same for an image that is UiBare.hlsl's (made), not the game's: its alpha says where the interface is
bool Covered(float4 shown, float4 bare, bool made)
{
	return made ? bare.a > 0.0 : Apart(shown.rgb, bare.rgb);
}
