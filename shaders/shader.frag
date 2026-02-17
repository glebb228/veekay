#version 450

layout (location = 0) in vec3 f_position;
layout (location = 1) in vec3 f_normal;
layout (location = 2) in vec2 f_uv;
layout (location = 3) in vec3 f_color;

layout (location = 0) out vec4 final_color;


layout (binding = 0, std140) uniform SceneUniforms {

    mat4 view_projection;

    vec4 camera_position;

    // direction to the light source
    vec4 dir_light_dir;

    // color and intensity of light
    vec4 dir_light_color;

    float time;
};


layout (binding = 1, std140) uniform ModelUniforms {
    mat4 model;

    vec4 albedo_color;
    vec4 specular_color;

    vec4 misc;
};


// samplers for textures
layout (set = 1, binding = 0) uniform sampler2D u_albedo;
layout (set = 1, binding = 1) uniform sampler2D u_specular;
layout (set = 1, binding = 2) uniform sampler2D u_emissive;


struct PointLight {
    vec4 pos_int;
    vec4 color_radius;
    vec4 atten;
};


layout(std430, set = 0, binding = 2) readonly buffer PointLightsBlock {

    int numPointLights;

    int pad0;
    int pad1;
    int pad2;

    PointLight pointLights[];
};


struct SpotLight {

    vec4 pos_int;
    vec4 dir_inner;

    vec4 color_outer;
    vec4 atten;
};

layout(std430, set = 0, binding = 3) readonly buffer SpotLightsBlock {

    int numSpotLights;

    int spad0;
    int spad1;
    int spad2;

    SpotLight spotLights[];
};


// for spot lights and point lights
float calculateLightAttenuation(vec3 lightWorldPosition, vec3 fragmentWorldPosition, vec3 attenuationCoefficients) {

    float distanceToLight = length(lightWorldPosition - fragmentWorldPosition);
    float constantTerm = attenuationCoefficients.x;
    float linearTerm = attenuationCoefficients.y;
    float quadraticTerm = attenuationCoefficients.z;

    float attenuation = constantTerm +
                        linearTerm * distanceToLight +
                        quadraticTerm * distanceToLight * distanceToLight;

    return 1.0 / max(0.0001, attenuation);
}


// diffuse component for Blinn Phong
vec3 calculateDiffuse(vec3 surfaceNormal, vec3 lightDirection, vec3 surfaceAlbedo) {

    float lambertTerm = max(dot(surfaceNormal, lightDirection), 0.0);

    return surfaceAlbedo * lambertTerm;
}


// specular component for Blinn Phong
vec3 calculateSpecular(vec3 surfaceNormal, vec3 viewDirection, vec3 lightDirection,
                       vec3 surfaceSpecular, float shininessExponent) {

    vec3 halfVector = normalize(lightDirection + viewDirection);

    float specularTerm = max(dot(surfaceNormal, halfVector), 0.0);
    float specularFactor = pow(specularTerm, shininessExponent);

    return surfaceSpecular * specularFactor;
}


vec3 calculateBlinnPhongLighting(
    vec3 surfaceNormal,
    vec3 viewDirection,
    vec3 lightDirection,
    vec3 lightColor,
    float lightIntensity,
    vec3 surfaceAlbedo,
    vec3 surfaceSpecular,
    float shininessExponent
) {

    vec3 diffuse = calculateDiffuse(surfaceNormal, lightDirection, surfaceAlbedo);

    vec3 specular = calculateSpecular(surfaceNormal, viewDirection, lightDirection,
                                      surfaceSpecular, shininessExponent);

    return (diffuse + specular) * lightColor * lightIntensity;
}


// noise value for animation effects
float calculateNoiseValue(vec2 coordinates) {

    float hashInput = dot(coordinates, vec2(12.9898, 78.233));
    return fract(sin(hashInput) * 43758.5453);
}


void main() {

    // getting parameters for materials
    float shininess = misc.x;
    float emissiveStrength = misc.y;
    float opacity = misc.z;
    float specularScale = misc.w;

    vec3 surfaceNormal = normalize(f_normal);
    vec3 viewDirection = normalize(camera_position.xyz - f_position);

    vec2 textureCoordinates = f_uv;

    bool isLavaMaterial = specularScale < 0.0;
    bool isWaterMaterial = !isLavaMaterial;

    float currentTime = time;

    if (isWaterMaterial) {

      vec2 waterFlow = vec2(sin(currentTime * 0.35), cos(currentTime * 0.27)) * 0.02;
      textureCoordinates += waterFlow;

    } else {

      textureCoordinates += vec2(currentTime * 0.05, -currentTime * 0.02);

      vec2 cellGrid = floor(textureCoordinates * 6.0);

      float cellNoiseValue = calculateNoiseValue(cellGrid + floor(currentTime * 0.4));

      vec2 jitterOffset = vec2(
        calculateNoiseValue(cellGrid + 1.23),
        calculateNoiseValue(cellGrid + 7.89)
      ) - 0.5;

      textureCoordinates += jitterOffset * (cellNoiseValue * 0.12);
    }

    // values from textures
    vec4 albedoSample = texture(u_albedo, textureCoordinates);
    vec3 textureAlbedo = albedoSample.bgr;
    vec3 textureSpecular = texture(u_specular, f_uv).bgr;
    vec3 emissiveTexture = texture(u_emissive, f_uv).bgr;
    float emissiveAlphaChannel = texture(u_emissive, f_uv).a;

    vec3 surfaceAlbedo = textureAlbedo * albedo_color.xyz * f_color;

    float specularTextureIntensity = (textureSpecular.r + textureSpecular.g + textureSpecular.b) / 3.0;
    vec3 surfaceSpecularColor = specular_color.xyz * specularTextureIntensity * abs(specularScale);

    float maximumSpecular = 1.5;
    if (isLavaMaterial) {
        surfaceSpecularColor *= 0.6;
        maximumSpecular = 0.6;
    }
    surfaceSpecularColor = clamp(surfaceSpecularColor, vec3(0.0), vec3(maximumSpecular));

    vec3 ambientLight = vec3(0.01);
    vec3 finalPixelColor = ambientLight * surfaceAlbedo;

    // sun light
    {
      if (dir_light_dir.w > 0.5) {
          vec3 lightDirection = normalize(dir_light_dir.xyz);
          float lightIntensity = dir_light_color.w;
          vec3 directionalLightColor = dir_light_color.xyz;

          float lambertTerm = max(dot(surfaceNormal, lightDirection), 0.0);
          vec3 halfVector = normalize(lightDirection + viewDirection);
          float blinnTerm = max(dot(surfaceNormal, halfVector), 0.0);

          vec3 diffuseComponent = surfaceAlbedo * lambertTerm;
          vec3 specularComponent = surfaceSpecularColor * pow(blinnTerm, shininess);

          finalPixelColor += (diffuseComponent + specularComponent) *
                         directionalLightColor * lightIntensity;
        }
    }

    // point lights
    for (int i = 0; i < numPointLights; ++i) {
        PointLight pointLight = pointLights[i];

        if (pointLight.atten.w < 0.5) {
            continue;
        }

        vec3 lightWorldPosition = pointLight.pos_int.xyz;
        float lightIntensity = pointLight.pos_int.w;
        vec3 pointLightColor = pointLight.color_radius.xyz;
        vec3 attenuationFactors = pointLight.atten.xyz;

        vec3 lightDirection = normalize(lightWorldPosition - f_position);
        float attenuation = calculateLightAttenuation(
          lightWorldPosition,
          f_position,
          attenuationFactors
        );

        float lightRadius = pointLight.color_radius.w;
        if (lightRadius > 0.001) {
          float distanceToLight = length(lightWorldPosition - f_position);
          float radialAttenuation = clamp(1.0 - (distanceToLight / lightRadius), 0.0, 1.0);
          attenuation *= radialAttenuation;
        }

        vec3 lightContribution = calculateBlinnPhongLighting(
          surfaceNormal,
          viewDirection,
          lightDirection,
          pointLightColor,
          lightIntensity,
          surfaceAlbedo,
          surfaceSpecularColor,
          shininess
        );

        finalPixelColor += lightContribution * attenuation;
    }

    // spot lights
    for (int i = 0; i < numSpotLights; ++i) {
        SpotLight spotLight = spotLights[i];

        if (spotLight.atten.w < 0.5) {
            continue;
        }

        vec3 spotLightPosition = spotLight.pos_int.xyz;
        float spotLightIntensity = spotLight.pos_int.w;
        vec3 spotLightColor = spotLight.color_outer.xyz;
        vec3 spotLightDirection = normalize(spotLight.dir_inner.xyz);
        float innerConeCosine = spotLight.dir_inner.w;
        float outerConeCosine = spotLight.color_outer.w;
        vec3 attenuationCoefficients = spotLight.atten.xyz;

        vec3 lightDirection = normalize(spotLightPosition - f_position);
        float cosineToLightAxis = dot(-spotLightDirection, lightDirection);
        float spotlightFactor = smoothstep(outerConeCosine, innerConeCosine, cosineToLightAxis);
        float attenuation = calculateLightAttenuation(
          spotLightPosition,
          f_position,
          attenuationCoefficients
        );

        vec3 lightContribution = calculateBlinnPhongLighting(
          surfaceNormal,
          viewDirection,
          lightDirection,
          spotLightColor,
          spotLightIntensity,
          surfaceAlbedo,
          surfaceSpecularColor,
          shininess
        );

        finalPixelColor += lightContribution * attenuation * spotlightFactor;
    }

    // emissive
    if (emissiveAlphaChannel > 0.0001 && emissiveStrength > 0.0001) {
        vec3 emissiveContribution = emissiveTexture * emissiveStrength * emissiveAlphaChannel;
        finalPixelColor += emissiveContribution;
    }

    float finalAlpha = opacity * albedoSample.a;

    finalPixelColor = max(finalPixelColor, vec3(0.0));
    finalPixelColor = min(finalPixelColor, vec3(1.0));

    final_color = vec4(finalPixelColor, 1.0f);
}