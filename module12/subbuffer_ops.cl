
__kernel void square_op(__global float4 * data)
{
   size_t i = get_global_id(0);
   data[i] = data[i] * data[i];
}

__kernel void add_scalar_op(__global float4 * data, const float value)
{   
    size_t i = get_global_id(0);
    data[i] = data[i] + value;
}

__kernel void clamp_op(__global float4 * data, const float lo, const float hi)
{
    size_t i = get_global_id(0);
    data[i] = clamp(data[i], lo, hi);
}

__kernel void scale_op(__global float4 * data, const float factor)
{
    size_t i = get_global_id(0);
    data[i] = data[i] * factor;
}
