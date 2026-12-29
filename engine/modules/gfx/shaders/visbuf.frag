#version 460
#extension GL_EXT_mesh_shader : require

layout(location = 0) perprimitiveEXT flat in uint inVisId;
layout(location = 0) out uint outVisBuf;

void main() {
    outVisBuf = inVisId;
}
