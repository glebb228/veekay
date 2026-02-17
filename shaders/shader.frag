#version 450

struct SpotLight {
    vec3 position;
    float range;

    vec3 direction;
    float intensity;

    vec3 color;
    float inner_cos;

    float outer_cos;
    float _pad0;
    float _pad1;
    float _pad2;
};

layout (location = 0) in vec3 f_position;
layout (location = 1) in vec3 f_normal;
layout (location = 2) in vec2 f_uv;

layout (location = 0) out vec4 final_color;

layout(binding = 0, std140) uniform SceneUniforms {
    mat4 view_projection;

    vec3 view_position;
    float _pad0;

    vec3 ambient_light_intensity;
    float _pad1;

    vec3 sun_light_direction;
    float _pad2;

    vec3 sun_light_color;
    float _pad3;

    uint spot_lights_count;
    uint _pad4_0;
    uint _pad4_1;
    uint _pad4_2;
} scene;

layout (binding = 1, std140) uniform ModelUniforms {
    mat4 model;

    vec3 albedo_color;
    float _pad10;

    vec3 specular_color;
    float _pad12;

    float shininess;
    uint _pad13_0;
    uint _pad13_1;
    uint _pad13_2;
} model;

layout(binding = 2, std430) readonly buffer SpotLights {
    SpotLight spot_lights[];
};

vec3 blinnPhong(vec3 lightDir, vec3 normal, vec3 viewDir, vec3 lightColor) {
    float diff = max(dot(normal, lightDir), 0.0);
    vec3 diffuse = diff * model.albedo_color * lightColor;

    vec3 halfDir = normalize(lightDir + viewDir);
    float sp = pow(max(dot(normal, halfDir), 0.0), model.shininess);
    vec3 specular = sp * model.specular_color * lightColor;

    return diffuse + specular;
}

// inverse-square attenuation with cutoff by range
float invSquareAtt(float dist, float range) {
    // мягко обнуляем за пределами range
    if (dist >= range) return 0.0;

    // чтобы не взрывалось около нуля
    float d2 = max(dist * dist, 1e-4);
    float att = 1.0 / d2;

    // дополнительно “приземлим” к 0 на краю range (чтобы не было резкого обрыва)
    float t = dist / range;
    float fade = (1.0 - t);
    fade *= fade;

    return att * fade;
}

// smooth cone edges between inner and outer cos
float smoothCone(float cosTheta, float innerCos, float outerCos) {
    // innerCos > outerCos (потому что cos у меньшего угла больше)
    return clamp((cosTheta - outerCos) / max(innerCos - outerCos, 1e-4), 0.0, 1.0);
}

vec3 calcSun(vec3 normal, vec3 viewDir) {
    vec3 L = normalize(-scene.sun_light_direction);
    return blinnPhong(L, normal, viewDir, scene.sun_light_color);
}

vec3 calcSpot(SpotLight light, vec3 normal, vec3 viewDir) {
    vec3 toLight = light.position - f_position;
    float dist = length(toLight);
    if (dist >= light.range) return vec3(0.0);

    vec3 L = toLight / max(dist, 1e-6);

    // cos between spotlight forward and direction to fragment
    float cosTheta = dot(L, normalize(-light.direction));
    if (cosTheta <= light.outer_cos) return vec3(0.0);

    float cone = smoothCone(cosTheta, light.inner_cos, light.outer_cos);
    float att = invSquareAtt(dist, light.range);

    vec3 color = light.color * light.intensity;
    return blinnPhong(L, normal, viewDir, color) * cone * att;
}

void main() {
    vec3 N = normalize(f_normal);
    vec3 V = normalize(scene.view_position - f_position);

    vec3 result = model.albedo_color * scene.ambient_light_intensity;

    // directional
    result += calcSun(N, V);

    // spotlights
    for (uint i = 0u; i < scene.spot_lights_count; ++i) {
        result += calcSpot(spot_lights[i], N, V);
    }

    final_color = vec4(result, 1.0);
}
