#include <cstdint>
#include <vector>
#include <iostream>
#include <fstream>
#include <cmath>

#include <veekay/veekay.hpp>

#include <vulkan/vulkan_core.h>
#include <imgui.h>
#include <lodepng.h>

#ifndef M_PI
constexpr float M_PI = 3.14159265358979323846f;
#endif

namespace
{

    struct Vector
    {
        float x, y, z;
    };

    constexpr uint32_t max_models = 1024;
    constexpr uint32_t max_materials = 8;
    const uint32_t max_point_lights = 8;
    const uint32_t max_spot_lights = 4;

    int point_lights_number = 0;
    int spot_lights_number = 0;
    float current_time = 0.0f;

    const float mouse_speed = 0.1f;
    const float mouse_sens = 0.0025f;

    struct SceneUniforms
    {
        veekay::mat4 view_projection;
        veekay::vec4 camera_position;
        veekay::vec4 dir_light_dir;
        veekay::vec4 dir_light_color;
        float time;
    };

    /*
     * misc.x = shininess
     * misc.y = emissive strength
     * misc.z = opacity
     * misc.w = flags or specular scale
     * */
    struct ModelUniforms
    {
        veekay::mat4 model;
        veekay::vec4 albedo_color;
        veekay::vec4 specular_color;
        veekay::vec4 misc;
    };

    struct PointLightCPU
    {

        // position and intensity
        veekay::vec4 pos_int;

        // color and radius
        veekay::vec4 color_radius;

        // parameters of attenuation
        veekay::vec4 atten;
    };

    struct SpotLightCPU
    {

        // position and intensity
        veekay::vec4 pos_int;

        // direction and inner degree
        veekay::vec4 dir_inner;

        // color and outer degree
        veekay::vec4 color_outer;

        // parameters of attenuation
        veekay::vec4 atten;
    };

    struct Vertex
    {
        veekay::vec3 position;
        veekay::vec3 normal;
        veekay::vec2 uv;
        veekay::vec3 color;
    };

    struct Mesh
    {
        veekay::graphics::Buffer *vertex_buffer;
        veekay::graphics::Buffer *index_buffer;
        uint32_t indices;
    };

    struct Transform
    {
        veekay::vec3 position = {};
        veekay::vec3 scale = {1.0f, 1.0f, 1.0f};
        veekay::vec3 rotation = {};

        // NOTE: Model matrix (translation, rotation and scaling)
        veekay::mat4 matrix() const;
    };

    struct Model
    {
        Mesh mesh;
        Transform transform;
        veekay::vec3 albedo_color = {1.0f, 1.0f, 1.0f};
        veekay::vec3 specular_color = {1.0f, 1.0f, 1.0f};
        float shininess = 32.0f;
        int material_id = 0;

        float emissive_strength = 0.0f;
        float opacity = 1.0f;
        float specular_scale = 1.0f;
    };

    enum class CameraViewMode
    {
        LookAt,
        TransformInverse
    };

    CameraViewMode camera_view_mode = CameraViewMode::LookAt;

    struct Camera
    {
        constexpr static float default_fov = 60.0f;
        constexpr static float default_near_plane = 0.01f;
        constexpr static float default_far_plane = 100.0f;

        // world up vector
        veekay::vec3 up = {0.0f, 1.0f, 0.0f};

        veekay::vec3 position = {};
        veekay::vec3 rotation = {};

        float fov = default_fov;
        float near_plane = default_near_plane;
        float far_plane = default_far_plane;

        // NOTE: View matrix of camera (inverse of a transform)
        veekay::mat4 view() const;

        // NOTE: View and projection composition
        veekay::mat4 view_projection(float aspect_ratio) const;
    };

    // NOTE: Scene objects
    inline namespace
    {

        Camera camera{
            .position = {0.0f, -0.5f, -3.0f}};

        std::vector<Model> models;
    }

    // NOTE: Vulkan objects
    inline namespace
    {
        VkShaderModule vertex_shader_module;
        VkShaderModule fragment_shader_module;

        VkDescriptorPool descriptor_pool;

        // layouts for data descriptions, sets for specific data
        VkDescriptorSetLayout scene_set_layout = VK_NULL_HANDLE;
        VkDescriptorSetLayout material_set_layout = VK_NULL_HANDLE;
        VkDescriptorSet scene_descriptor_set = VK_NULL_HANDLE;

        std::vector<VkDescriptorSet> material_descriptor_sets;

        VkPipelineLayout pipeline_layout;
        VkPipeline pipeline;

        veekay::graphics::Buffer *scene_uniforms_buffer;
        veekay::graphics::Buffer *model_uniforms_buffer;

        Mesh plane_mesh;
        Mesh cube_mesh;

        // dynamic buffers of light sources (updating using mmap)
        veekay::graphics::Buffer *point_lights_ssbo = nullptr;
        veekay::graphics::Buffer *spot_lights_ssbo = nullptr;

        veekay::graphics::Texture *missing_texture;
        VkSampler missing_texture_sampler;

        // default textures and samplers
        veekay::graphics::Texture *empty_specular;
        VkSampler empty_specular_sampler;

        veekay::graphics::Texture *empty_emissive;
        VkSampler empty_emissive_sampler;

        VkSampler material_sampler = VK_NULL_HANDLE;

        // struct for material of 3D object
        struct Material
        {
            veekay::graphics::Texture *albedo = nullptr;
            veekay::graphics::Texture *specular = nullptr;
            veekay::graphics::Texture *emissive = nullptr;
            VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
        };

        std::vector<Material> materials;
    }

    static veekay::graphics::Texture *loadTextureFromPNG(VkCommandBuffer cmd, const char *path)
    {
        std::vector<unsigned char> image;
        unsigned width, height;

        unsigned result_decode = lodepng::decode(image, width, height, path);

        if (result_decode)
        {
            std::cerr << "Failed to load image (PNG) '" << path << "' : " << result_decode << "\n";
            return nullptr;
        }

        std::vector<uint32_t> pixels(width * height);

        // image contains [R, G, B, A, R, G, B, A...]
        for (size_t i = 0; i < width * height; ++i)
        {
            uint8_t r_component = image[4 * i + 0];
            uint8_t g_component = image[4 * i + 1];
            uint8_t b_component = image[4 * i + 2];
            uint8_t a_component = image[4 * i + 3];
            pixels[i] = (uint32_t(a_component) << 24) |
                        (uint32_t(b_component) << 16) |
                        (uint32_t(g_component) << 8) |
                        uint32_t(r_component);
        }

        return new veekay::graphics::Texture(cmd, width, height, VK_FORMAT_B8G8R8A8_UNORM, pixels.data());
    }

    veekay::mat4 Transform::matrix() const
    {
        auto translated_mat = veekay::mat4::translation(position);
        auto scaled_mat = veekay::mat4::scaling(scale);

        veekay::mat4 x_rot = veekay::mat4::rotation({1.0f, 0.0f, 0.0f}, rotation.x);
        veekay::mat4 y_rot = veekay::mat4::rotation({0.0f, 1.0f, 0.0f}, rotation.y);
        veekay::mat4 z_rot = veekay::mat4::rotation({0.0f, 0.0f, 1.0f}, rotation.z);
        veekay::mat4 rotated = z_rot * y_rot * x_rot;

        return scaled_mat * rotated * translated_mat;
    }

    veekay::mat4 lookAt(const veekay::vec3 &eye_vtr, const veekay::vec3 &target, const veekay::vec3 &world_y)
    {

        veekay::vec3 f = veekay::vec3::normalized(target - eye_vtr);

        veekay::vec3 s = veekay::vec3::normalized(veekay::vec3::cross(f, world_y));

        veekay::vec3 u = veekay::vec3::cross(s, f);

        veekay::mat4 result = veekay::mat4::identity();

        result.columns[0] = veekay::vec4{s.x,
                                         u.x,
                                         -f.x,
                                         0.0f};

        result.columns[1] = veekay::vec4{s.y,
                                         u.y,
                                         -f.y,
                                         0.0f};

        result.columns[2] = veekay::vec4{s.z,
                                         u.z,
                                         -f.z,
                                         0.0f};

        result.columns[3] = veekay::vec4{
            -veekay::vec3::dot(s, eye_vtr),
            -veekay::vec3::dot(u, eye_vtr),
            veekay::vec3::dot(f, eye_vtr),
            1.0f};

        return result;
    }

    veekay::mat4 Camera::view() const
    {

        float cp = cosf(rotation.x);
        veekay::vec3 forward = {-cp * sinf(rotation.y),
                                sinf(rotation.x),
                                -cp * cosf(rotation.y)};

        if (camera_view_mode == CameraViewMode::LookAt)
        {
            veekay::vec3 center = position + forward;
            return lookAt(position, center, up);
        }
        else
        {

            veekay::vec3 right = veekay::vec3::normalized(veekay::vec3::cross(forward, up));
            veekay::vec3 camera_up = veekay::vec3::cross(right, forward);

            veekay::mat4 rotated = veekay::mat4::identity();

            rotated.columns[0] = veekay::vec4{right.x,
                                              right.y,
                                              right.z,
                                              0.0f};

            rotated.columns[1] = veekay::vec4{camera_up.x,
                                              camera_up.y,
                                              camera_up.z,
                                              0.0f};

            rotated.columns[2] = veekay::vec4{-forward.x,
                                              -forward.y,
                                              -forward.z,
                                              0.0f};

            rotated.columns[3] = veekay::vec4{0.0f, 0.0f, 0.0f, 1.0f};

            auto translated = veekay::mat4::translation(position);
            auto camera_matrix = rotated * translated;
            return veekay::mat4::inverse(camera_matrix);
        }
    }

    veekay::mat4 Camera::view_projection(float aspect_ratio) const
    {
        auto projection = veekay::mat4::projection(fov, aspect_ratio, near_plane, far_plane);
        return view() * projection;
    }

    // NOTE: Loads shader byte code from file
    // NOTE: Your shaders are compiled via CMake with this code too, look it up
    VkShaderModule loadShaderModule(const char *path)
    {
        std::ifstream file(path, std::ios::binary | std::ios::ate);

        if (!file.is_open())
        {
            return VK_NULL_HANDLE;
        }

        size_t size = file.tellg();
        std::vector<uint32_t> buffer(size / sizeof(uint32_t));
        file.seekg(0);
        file.read(reinterpret_cast<char *>(buffer.data()), size);
        file.close();

        VkShaderModuleCreateInfo info{
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = size,
            .pCode = buffer.data(),
        };

        VkShaderModule result;
        if (vkCreateShaderModule(veekay::app.vk_device, &info, nullptr, &result) != VK_SUCCESS)
        {
            return nullptr;
        }

        return result;
    }

    void initialize(VkCommandBuffer cmd)
    {
        VkDevice &device = veekay::app.vk_device;
        VkPhysicalDevice &physical_device = veekay::app.vk_physical_device;

        { // NOTE: Build graphics pipeline
            vertex_shader_module = loadShaderModule("./shaders/shader.vert.spv");
            if (!vertex_shader_module)
            {
                std::cerr << "Failed to load Vulkan vertex shader from file\n";
                veekay::app.running = false;
                return;
            }

            fragment_shader_module = loadShaderModule("./shaders/shader.frag.spv");
            if (!fragment_shader_module)
            {
                std::cerr << "Failed to load Vulkan fragment shader from file\n";
                veekay::app.running = false;
                return;
            }

            VkPipelineShaderStageCreateInfo stage_infos[2];

            // NOTE: Vertex shader stage
            stage_infos[0] = VkPipelineShaderStageCreateInfo{
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_VERTEX_BIT,
                .module = vertex_shader_module,
                .pName = "main",
            };

            // NOTE: Fragment shader stage
            stage_infos[1] = VkPipelineShaderStageCreateInfo{
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
                .module = fragment_shader_module,
                .pName = "main",
            };

            // NOTE: How many bytes does a vertex take?
            VkVertexInputBindingDescription buffer_binding{
                .binding = 0,
                .stride = sizeof(Vertex),
                .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
            };

            // NOTE: Declare vertex attributes
            VkVertexInputAttributeDescription attributes[] = {
                {
                    .location = 0,                        // NOTE: First attribute
                    .binding = 0,                         // NOTE: First vertex buffer
                    .format = VK_FORMAT_R32G32B32_SFLOAT, // NOTE: 3-component vector of floats
                    .offset = offsetof(Vertex, position), // NOTE: Offset of "position" field in a Vertex struct
                },
                {
                    .location = 1,
                    .binding = 0,
                    .format = VK_FORMAT_R32G32B32_SFLOAT,
                    .offset = offsetof(Vertex, normal),
                },
                {
                    .location = 2,
                    .binding = 0,
                    .format = VK_FORMAT_R32G32_SFLOAT,
                    .offset = offsetof(Vertex, uv),
                },
                // to pass the vertex color to the vertex shader
                {
                    .location = 3,
                    .binding = 0,
                    .format = VK_FORMAT_R32G32B32_SFLOAT,
                    .offset = offsetof(Vertex, color),
                },
            };

            // NOTE: Describe inputs
            VkPipelineVertexInputStateCreateInfo input_state_info{
                .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
                .vertexBindingDescriptionCount = 1,
                .pVertexBindingDescriptions = &buffer_binding,
                .vertexAttributeDescriptionCount = sizeof(attributes) / sizeof(attributes[0]),
                .pVertexAttributeDescriptions = attributes,
            };

            // NOTE: Every three vertices make up a triangle,
            //       so our vertex buffer contains a "list of triangles"
            VkPipelineInputAssemblyStateCreateInfo assembly_state_info{
                .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            };

            // NOTE: Declare clockwise triangle order as front-facing
            //       Discard triangles that are facing away
            //       Fill triangles, don't draw lines instaed
            VkPipelineRasterizationStateCreateInfo raster_info{
                .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                .polygonMode = VK_POLYGON_MODE_FILL,
                .cullMode = VK_CULL_MODE_BACK_BIT,
                .frontFace = VK_FRONT_FACE_CLOCKWISE,
                .lineWidth = 1.0f,
            };

            // NOTE: Use 1 sample per pixel
            VkPipelineMultisampleStateCreateInfo sample_info{
                .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
                .sampleShadingEnable = false,
                .minSampleShading = 1.0f,
            };

            VkViewport viewport{
                .x = 0.0f,
                .y = 0.0f,
                .width = static_cast<float>(veekay::app.window_width),
                .height = static_cast<float>(veekay::app.window_height),
                .minDepth = 0.0f,
                .maxDepth = 1.0f,
            };

            VkRect2D scissor{
                .offset = {0, 0},
                .extent = {veekay::app.window_width, veekay::app.window_height},
            };

            // NOTE: Let rasterizer draw on the entire window
            VkPipelineViewportStateCreateInfo viewport_info{
                .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,

                .viewportCount = 1,
                .pViewports = &viewport,

                .scissorCount = 1,
                .pScissors = &scissor,
            };

            // NOTE: Let rasterizer perform depth-testing and overwrite depth values on condition pass
            VkPipelineDepthStencilStateCreateInfo depth_info{
                .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
                .depthTestEnable = true,
                .depthWriteEnable = true,
                .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
            };

            // NOTE: Let fragment shader write all the color channels
            VkPipelineColorBlendAttachmentState attachment_info{
                // enabling and configuring of alpha blending
                .blendEnable = VK_TRUE,
                .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
                .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                .colorBlendOp = VK_BLEND_OP_ADD,
                .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
                .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                .alphaBlendOp = VK_BLEND_OP_ADD,
                .colorWriteMask = VK_COLOR_COMPONENT_R_BIT |
                                  VK_COLOR_COMPONENT_G_BIT |
                                  VK_COLOR_COMPONENT_B_BIT |
                                  VK_COLOR_COMPONENT_A_BIT,
            };

            // NOTE: Let rasterizer just copy resulting pixels onto a buffer, don't blend
            VkPipelineColorBlendStateCreateInfo blend_info{
                .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,

                .logicOpEnable = false,
                .logicOp = VK_LOGIC_OP_COPY,

                .attachmentCount = 1,
                .pAttachments = &attachment_info};

            {
                VkDescriptorPoolSize pools[] = {
                    {
                        .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                        .descriptorCount = 8,
                    },
                    {
                        .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
                        .descriptorCount = 8,
                    },
                    {
                        // descriptors for textures
                        .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        .descriptorCount = (uint32_t)(max_materials * 3),
                    },
                    {
                        .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        .descriptorCount = 8,
                    }};

                VkDescriptorPoolCreateInfo info{
                    .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                    .maxSets = 1 + max_materials,
                    .poolSizeCount = sizeof(pools) / sizeof(pools[0]),
                    .pPoolSizes = pools,
                };

                if (vkCreateDescriptorPool(device, &info, nullptr,
                                           &descriptor_pool) != VK_SUCCESS)
                {
                    std::cerr << "Failed to create Vulkan descriptor pool\n";
                    veekay::app.running = false;
                    return;
                }
            }
            {
                VkDescriptorSetLayoutBinding bindings[] = {
                    {
                        .binding = 0,
                        .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                        .descriptorCount = 1,
                        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                    },
                    {
                        .binding = 1,
                        .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
                        .descriptorCount = 1,
                        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                    },
                    {.binding = 2,
                     .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                     .descriptorCount = 1,
                     .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT},
                    {.binding = 3,
                     .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                     .descriptorCount = 1,
                     .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT}};

                VkDescriptorSetLayoutCreateInfo info{
                    .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                    .bindingCount = sizeof(bindings) / sizeof(bindings[0]),
                    .pBindings = bindings,
                };

                if (vkCreateDescriptorSetLayout(device, &info, nullptr,
                                                &scene_set_layout) != VK_SUCCESS)
                {
                    std::cerr << "Failed to create Vulkan descriptor set layout\n";
                    veekay::app.running = false;
                    return;
                }
            }

            // binding materials
            {
                VkDescriptorSetLayoutBinding material_bindings[] = {
                    {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
                    {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
                    {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
                };

                VkDescriptorSetLayoutCreateInfo info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                                     .bindingCount = (uint32_t)(sizeof(material_bindings) / sizeof(material_bindings[0])),
                                                     .pBindings = material_bindings};

                if (vkCreateDescriptorSetLayout(device, &info, nullptr, &material_set_layout) != VK_SUCCESS)
                {
                    std::cerr << "Failed to create material descriptor set layout.\n";
                    veekay::app.running = false;
                    return;
                }
            }

            // NOTE: Declare external data sources, only push constants this time
            {
                VkDescriptorSetLayout setLayouts[] = {scene_set_layout, material_set_layout};

                VkPipelineLayoutCreateInfo layout_info{
                    .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                    .setLayoutCount = 2,
                    .pSetLayouts = setLayouts,
                };

                // NOTE: Create pipeline layout
                if (vkCreatePipelineLayout(device, &layout_info,
                                           nullptr, &pipeline_layout) != VK_SUCCESS)
                {
                    std::cerr << "Failed to create Vulkan pipeline layout\n";
                    veekay::app.running = false;
                    return;
                }
            }

            VkGraphicsPipelineCreateInfo info{
                .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                .stageCount = 2,
                .pStages = stage_infos,
                .pVertexInputState = &input_state_info,
                .pInputAssemblyState = &assembly_state_info,
                .pViewportState = &viewport_info,
                .pRasterizationState = &raster_info,
                .pMultisampleState = &sample_info,
                .pDepthStencilState = &depth_info,
                .pColorBlendState = &blend_info,
                .layout = pipeline_layout,
                .renderPass = veekay::app.vk_render_pass,
            };

            // NOTE: Create graphics pipeline
            if (vkCreateGraphicsPipelines(device, nullptr,
                                          1, &info, nullptr, &pipeline) != VK_SUCCESS)
            {
                std::cerr << "Failed to create Vulkan pipeline\n";
                veekay::app.running = false;
                return;
            }
        }

        {
            VkDescriptorSetAllocateInfo allocInfo{
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                .descriptorPool = descriptor_pool,
                .descriptorSetCount = 1,
                .pSetLayouts = &scene_set_layout,
            };

            if (vkAllocateDescriptorSets(device, &allocInfo, &scene_descriptor_set) != VK_SUCCESS)
            {
                std::cerr << "Failed to allocate scene descriptor set\n";
                veekay::app.running = false;
                return;
            }
        }

        {
            material_descriptor_sets.resize(max_materials);

            std::vector<VkDescriptorSetLayout> material_layouts(max_materials, material_set_layout);

            VkDescriptorSetAllocateInfo allocInfo{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                                  .descriptorPool = descriptor_pool,
                                                  .descriptorSetCount = (uint32_t)material_layouts.size(),
                                                  .pSetLayouts = material_layouts.data()};

            if (vkAllocateDescriptorSets(device, &allocInfo, material_descriptor_sets.data()) != VK_SUCCESS)
            {
                std::cerr << "Failed to allocate material descriptor sets.\n";
                veekay::app.running = false;
                return;
            }
        }

        scene_uniforms_buffer = new veekay::graphics::Buffer(
            sizeof(SceneUniforms),
            nullptr,
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);

        model_uniforms_buffer = new veekay::graphics::Buffer(
            max_models * veekay::graphics::Buffer::structureAlignment(sizeof(ModelUniforms)),
            nullptr,
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);

        size_t point_temp_size = sizeof(int) * 4 + max_point_lights * sizeof(PointLightCPU);
        size_t spot_temp_size = sizeof(int) * 4 + max_spot_lights * sizeof(SpotLightCPU);

        // creating ssbo
        point_lights_ssbo = new veekay::graphics::Buffer(point_temp_size, nullptr, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        spot_lights_ssbo = new veekay::graphics::Buffer(spot_temp_size, nullptr, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

        // NOTE: This texture and sampler is used when texture could not be loaded
        {
            VkSamplerCreateInfo info{
                .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
                .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            };

            if (vkCreateSampler(device, &info, nullptr, &missing_texture_sampler) != VK_SUCCESS)
            {
                std::cerr << "Failed to create Vulkan texture sampler\n";
                veekay::app.running = false;
                return;
            }

            uint32_t pixels[] = {
                0xff000000,
                0xffff00ff,
                0xffff00ff,
                0xff000000,
            };

            missing_texture = new veekay::graphics::Texture(cmd, 2, 2,
                                                            VK_FORMAT_B8G8R8A8_UNORM,
                                                            pixels);

            // creating empty textures

            if (vkCreateSampler(device, &info, nullptr, &empty_specular_sampler) != VK_SUCCESS)
            {
                std::cerr << "Failed to create Vulkan texture sampler\n";
                veekay::app.running = false;
                return;
            }

            uint32_t emptySpecularPixels[] = {
                0xff000000,
                0xff000000,
                0xff000000,
                0xff000000,
            };

            empty_specular = new veekay::graphics::Texture(cmd, 2, 2, VK_FORMAT_B8G8R8A8_UNORM, emptySpecularPixels);

            if (vkCreateSampler(device, &info, nullptr, &empty_emissive_sampler) != VK_SUCCESS)
            {
                std::cerr << "Failed to create Vulkan texture sampler\n";
                veekay::app.running = false;
                return;
            }

            uint32_t emptyEmissivePixels[] = {
                0x00000000,
                0x00000000,
                0x00000000,
                0x00000000,
            };

            empty_emissive = new veekay::graphics::Texture(cmd, 2, 2, VK_FORMAT_B8G8R8A8_UNORM, emptyEmissivePixels);
        }

        {
            VkSamplerCreateInfo sInfo{};
            sInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            sInfo.magFilter = VK_FILTER_LINEAR;
            sInfo.minFilter = VK_FILTER_LINEAR;
            sInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
            sInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
            sInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;

            if (vkCreateSampler(device, &sInfo, nullptr, &material_sampler) != VK_SUCCESS)
            {
                std::cerr << "Failed to create material sampler\n";
                veekay::app.running = false;
                return;
            }
        }

        {
            VkDescriptorBufferInfo buffer_infos[] = {
                {
                    .buffer = scene_uniforms_buffer->buffer,
                    .offset = 0,
                    .range = sizeof(SceneUniforms),
                },
                {
                    .buffer = model_uniforms_buffer->buffer,
                    .offset = 0,
                    .range = sizeof(ModelUniforms),
                },
                {
                    .buffer = point_lights_ssbo->buffer,
                    .offset = 0,
                    .range = VK_WHOLE_SIZE,
                },
                {
                    .buffer = spot_lights_ssbo->buffer,
                    .offset = 0,
                    .range = VK_WHOLE_SIZE,
                }};

            VkWriteDescriptorSet write_infos[] = {
                {
                    .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    .dstSet = scene_descriptor_set,
                    .dstBinding = 0,
                    .dstArrayElement = 0,
                    .descriptorCount = 1,
                    .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                    .pBufferInfo = &buffer_infos[0],
                },
                {
                    .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    .dstSet = scene_descriptor_set,
                    .dstBinding = 1,
                    .dstArrayElement = 0,
                    .descriptorCount = 1,
                    .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
                    .pBufferInfo = &buffer_infos[1],
                },
                {
                    .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    .dstSet = scene_descriptor_set,
                    .dstBinding = 2,
                    .dstArrayElement = 0,
                    .descriptorCount = 1,
                    .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    .pBufferInfo = &buffer_infos[2],
                },
                {
                    .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    .dstSet = scene_descriptor_set,
                    .dstBinding = 3,
                    .dstArrayElement = 0,
                    .descriptorCount = 1,
                    .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    .pBufferInfo = &buffer_infos[3],
                },
            };

            vkUpdateDescriptorSets(device, sizeof(write_infos) / sizeof(write_infos[0]),
                                   write_infos, 0, nullptr);
        }

        materials.resize(max_materials);
        // loading textures
        {
            materials[0].albedo = loadTextureFromPNG(cmd, "./assets/grass.png");

            if (!materials[0].albedo)
            {
                materials[0].albedo = missing_texture;
            }

            materials[0].specular = empty_specular;
            materials[0].emissive = empty_emissive;

            materials[1].albedo = loadTextureFromPNG(cmd, "./assets/leather.png");
            if (!materials[1].albedo)
            {
                materials[1].albedo = missing_texture;
            }
            materials[1].specular = empty_specular;
            materials[1].emissive = empty_emissive;

            if (!materials[1].emissive)
            {
                materials[1].emissive = empty_emissive;
            }

            materials[2].albedo = loadTextureFromPNG(cmd, "./assets/snow.png");

            if (!materials[2].albedo)
            {
                materials[2].albedo = missing_texture;
            }
            materials[2].specular = loadTextureFromPNG(cmd, "./assets/camen.png");
            materials[2].specular = empty_specular;

            materials[2].emissive = empty_emissive;
            materials[3].albedo = loadTextureFromPNG(cmd, "./assets/tree.png");
            if (!materials[3].albedo)
            {
                materials[3].albedo = missing_texture;
            }
            materials[3].specular = empty_specular;
            materials[3].emissive = empty_emissive;

            for (uint32_t i = 4; i < max_materials; ++i)
            {
                materials[i].albedo = missing_texture;
                materials[i].specular = empty_specular;
                materials[i].emissive = empty_emissive;
            }
        }

        for (uint32_t i = 0; i < max_materials; ++i)
        {

            VkDescriptorImageInfo albedoInfo{.sampler = material_sampler,
                                             .imageView = materials[i].albedo->view,
                                             .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

            VkDescriptorImageInfo specInfo{.sampler = material_sampler,
                                           .imageView = materials[i].specular->view,
                                           .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

            VkDescriptorImageInfo emissiveInfo{.sampler = material_sampler,
                                               .imageView = materials[i].emissive->view,
                                               .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

            // 3 for albedo, specular, emissive
            VkWriteDescriptorSet temp_writes[3]{};

            temp_writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            temp_writes[0].dstSet = material_descriptor_sets[i];
            temp_writes[0].dstBinding = 0;
            temp_writes[0].descriptorCount = 1;
            temp_writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            temp_writes[0].pImageInfo = &albedoInfo;

            temp_writes[1] = temp_writes[0];
            temp_writes[1].dstBinding = 1;
            temp_writes[1].pImageInfo = &specInfo;

            temp_writes[2] = temp_writes[0];
            temp_writes[2].dstBinding = 2;
            temp_writes[2].pImageInfo = &emissiveInfo;

            vkUpdateDescriptorSets(device, 3, temp_writes, 0, nullptr);

            // saving descriptor set in material structure
            materials[i].descriptor_set = material_descriptor_sets[i];
        }

        // NOTE: Plane mesh initialization
        {
            // (v0)------(v1)
            //  |  \       |
            //  |   `--,   |
            //  |       \  |
            // (v3)------(v2)
            std::vector<Vertex> vertices = {
                {{-5.0f, 0.0f, 5.0f}, {0.0f, -1.0f, 0.0f}, {0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}},
                {{5.0f, 0.0f, 5.0f}, {0.0f, -1.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f, 1.0f}},
                {{5.0f, 0.0f, -5.0f}, {0.0f, -1.0f, 0.0f}, {1.0f, 1.0f}, {1.0f, 1.0f, 1.0f}},
                {{-5.0f, 0.0f, -5.0f}, {0.0f, -1.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 1.0f, 1.0f}},
            };

            std::vector<uint32_t> indices = {
                0, 1, 2, 2, 3, 0};

            plane_mesh.vertex_buffer = new veekay::graphics::Buffer(
                vertices.size() * sizeof(Vertex), vertices.data(),
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);

            plane_mesh.index_buffer = new veekay::graphics::Buffer(
                indices.size() * sizeof(uint32_t), indices.data(),
                VK_BUFFER_USAGE_INDEX_BUFFER_BIT);

            plane_mesh.indices = uint32_t(indices.size());
        }

        // NOTE: Cube mesh initialization
        {
            std::vector<Vertex> vertices = {
                {{-0.5f, -0.5f, -0.5f}, {0.0f, 0.0f, -1.0f}, {0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}},
                {{+0.5f, -0.5f, -0.5f}, {0.0f, 0.0f, -1.0f}, {1.0f, 0.0f}, {1.0f, 1.0f, 1.0f}},
                {{+0.5f, +0.5f, -0.5f}, {0.0f, 0.0f, -1.0f}, {1.0f, 1.0f}, {1.0f, 1.0f, 1.0f}},
                {{-0.5f, +0.5f, -0.5f}, {0.0f, 0.0f, -1.0f}, {0.0f, 1.0f}, {1.0f, 1.0f, 1.0f}},
                {{+0.5f, -0.5f, -0.5f}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}},
                {{+0.5f, -0.5f, +0.5f}, {1.0f, 0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f, 1.0f}},
                {{+0.5f, +0.5f, +0.5f}, {1.0f, 0.0f, 0.0f}, {1.0f, 1.0f}, {1.0f, 1.0f, 1.0f}},
                {{+0.5f, +0.5f, -0.5f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 1.0f, 1.0f}},
                {{+0.5f, -0.5f, +0.5f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}},
                {{-0.5f, -0.5f, +0.5f}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f}, {1.0f, 1.0f, 1.0f}},
                {{-0.5f, +0.5f, +0.5f}, {0.0f, 0.0f, 1.0f}, {1.0f, 1.0f}, {1.0f, 1.0f, 1.0f}},
                {{+0.5f, +0.5f, +0.5f}, {0.0f, 0.0f, 1.0f}, {0.0f, 1.0f}, {1.0f, 1.0f, 1.0f}},
                {{-0.5f, -0.5f, +0.5f}, {-1.0f, 0.0f, 0.0f}, {0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}},
                {{-0.5f, -0.5f, -0.5f}, {-1.0f, 0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f, 1.0f}},
                {{-0.5f, +0.5f, -0.5f}, {-1.0f, 0.0f, 0.0f}, {1.0f, 1.0f}, {1.0f, 1.0f, 1.0f}},
                {{-0.5f, +0.5f, +0.5f}, {-1.0f, 0.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 1.0f, 1.0f}},
                {{-0.5f, -0.5f, +0.5f}, {0.0f, -1.0f, 0.0f}, {0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}},
                {{+0.5f, -0.5f, +0.5f}, {0.0f, -1.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f, 1.0f}},
                {{+0.5f, -0.5f, -0.5f}, {0.0f, -1.0f, 0.0f}, {1.0f, 1.0f}, {1.0f, 1.0f, 1.0f}},
                {{-0.5f, -0.5f, -0.5f}, {0.0f, -1.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 1.0f, 1.0f}},
                {{-0.5f, +0.5f, -0.5f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}},
                {{+0.5f, +0.5f, -0.5f}, {0.0f, 1.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f, 1.0f}},
                {{+0.5f, +0.5f, +0.5f}, {0.0f, 1.0f, 0.0f}, {1.0f, 1.0f}, {1.0f, 1.0f, 1.0f}},
                {{-0.5f, +0.5f, +0.5f}, {0.0f, 1.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 1.0f, 1.0f}},
            };

            std::vector<uint32_t> indices = {
                0,
                1,
                2,
                2,
                3,
                0,
                4,
                5,
                6,
                6,
                7,
                4,
                8,
                9,
                10,
                10,
                11,
                8,
                12,
                13,
                14,
                14,
                15,
                12,
                16,
                17,
                18,
                18,
                19,
                16,
                20,
                21,
                22,
                22,
                23,
                20,
            };

            cube_mesh.vertex_buffer = new veekay::graphics::Buffer(
                vertices.size() * sizeof(Vertex), vertices.data(),
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);

            cube_mesh.index_buffer = new veekay::graphics::Buffer(
                indices.size() * sizeof(uint32_t), indices.data(),
                VK_BUFFER_USAGE_INDEX_BUFFER_BIT);

            cube_mesh.indices = uint32_t(indices.size());
        }

        // NOTE: Add models to scene
        models.emplace_back(Model{
            .mesh = plane_mesh,
            .transform = Transform{},
            .albedo_color = veekay::vec3{1.0f, 1.0f, 1.0f},
            .material_id = 0,
            .emissive_strength = 0.0f,
            .opacity = 1.0f,
            .specular_scale = 1.0f});

        models.emplace_back(Model{
            .mesh = cube_mesh,
            .transform = Transform{
                .position = {-2.0f, -0.5f, -1.5f},
            },
            .albedo_color = veekay::vec3{1.0f, 1.0f, 1.0f},
            .material_id = 2,
            .emissive_strength = 0.0f,
            .opacity = 1.0f,
            .specular_scale = 1.0f});

        models.emplace_back(Model{
            .mesh = cube_mesh,
            .transform = Transform{
                .position = {1.5f, -0.5f, -0.5f},
            },
            .albedo_color = veekay::vec3{1.0f, 1.0f, 1.0f},
            .material_id = 1,
            .emissive_strength = 1.0f,
            .opacity = 1.0f,
            .specular_scale = -1.0f});

        models.emplace_back(Model{
            .mesh = cube_mesh,
            .transform = Transform{
                .position = {0.0f, -0.5f, 1.0f},
            },
            .albedo_color = veekay::vec3{1.0f, 1.0f, 1.0f},
            .material_id = 0,
            .emissive_strength = 0.0f,
            .opacity = 0.55f,
            .specular_scale = 1.6f});

        // ssbo initialization for point lights
        {
            char *current_memory = static_cast<char *>(point_lights_ssbo->mapped_region);

            int *header = reinterpret_cast<int *>(current_memory);

            header[0] = point_lights_number;

            header[1] = 0;
            header[2] = 0;
            header[3] = 0;

            PointLightCPU *scene_point_lights = reinterpret_cast<PointLightCPU *>(current_memory + 16);

            PointLightCPU pl{};
            pl.pos_int = veekay::vec4{0.0f,
                                      -1.0f,
                                      3.0f,
                                      3.6f};

            pl.color_radius = veekay::vec4{0.26f,
                                           0.36f,
                                           0.95f,
                                           10.0f};

            pl.atten = veekay::vec4{1.0f,
                                    0.09f,
                                    0.032f,
                                    1.0f};

            scene_point_lights[0] = pl;

            for (uint32_t i = 1; i < 8; ++i)
                scene_point_lights[i] = PointLightCPU{};
        }

        // ssbo initialization for spot lights
        {
            char *current_memory = static_cast<char *>(spot_lights_ssbo->mapped_region);

            int *header = reinterpret_cast<int *>(current_memory);

            header[0] = spot_lights_number;

            header[1] = 0;
            header[2] = 0;
            header[3] = 0;

            SpotLightCPU *scene_spot_lights = reinterpret_cast<SpotLightCPU *>(current_memory + 16);

            SpotLightCPU sl{};

            sl.pos_int = veekay::vec4{-2.0f,
                                      -7.0f,
                                      -1.0f,
                                      2.0f};

            veekay::vec3 dir = {0.0f,
                                1.0f,
                                0.0f};

            float inner_degree = 12.0f;
            float outer_degree = 18.0f;

            sl.dir_inner = veekay::vec4{dir.x,
                                        dir.y,
                                        dir.z,
                                        cosf(inner_degree * M_PI / 180.0f)};

            sl.color_outer = veekay::vec4{1.0f,
                                          0.0f,
                                          0.0f,
                                          (cosf(outer_degree * M_PI / 180.0f))};

            sl.atten = veekay::vec4{1.0f, 0.09f, 0.032f, 1.0f};

            scene_spot_lights[0] = sl;

            for (uint32_t i = 1; i < 4; ++i)
                scene_spot_lights[i] = SpotLightCPU{};
        }
    }

    // NOTE: Destroy resources here, do not cause leaks in your program!
    void shutdown()
    {
        VkDevice &device = veekay::app.vk_device;

        if (material_sampler)
        {
            vkDestroySampler(device, material_sampler, nullptr);
        }

        if (missing_texture_sampler)
        {
            vkDestroySampler(device, missing_texture_sampler, nullptr);
        }

        for (auto &mat : materials)
        {
            if (mat.albedo && mat.albedo != missing_texture)
                delete mat.albedo;
            if (mat.specular && mat.specular != empty_specular)
                delete mat.specular;
            if (mat.emissive && mat.emissive != empty_emissive)
                delete mat.emissive;
        }

        delete missing_texture;

        if (empty_specular_sampler)
        {
            vkDestroySampler(device, empty_specular_sampler, nullptr);
        }

        delete empty_specular;

        if (empty_emissive_sampler)
        {
            vkDestroySampler(device, empty_emissive_sampler, nullptr);
        }

        delete empty_emissive;

        delete cube_mesh.index_buffer;
        delete cube_mesh.vertex_buffer;

        delete plane_mesh.index_buffer;
        delete plane_mesh.vertex_buffer;

        delete point_lights_ssbo;
        delete spot_lights_ssbo;

        delete model_uniforms_buffer;
        delete scene_uniforms_buffer;

        if (scene_set_layout)
        {
            vkDestroyDescriptorSetLayout(device, scene_set_layout, nullptr);
        }

        if (material_set_layout)
        {
            vkDestroyDescriptorSetLayout(device, material_set_layout, nullptr);
        }

        if (descriptor_pool)
        {
            vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
        }

        vkDestroyPipeline(device, pipeline, nullptr);
        vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
        vkDestroyShaderModule(device, fragment_shader_module, nullptr);
        vkDestroyShaderModule(device, vertex_shader_module, nullptr);
    }

    void update(double time)
    {
        current_time = static_cast<float>(time);

        ImGui::Begin("SETTINGS");

        ImGui::Text("CAMERA PARAMETERS");
        ImGui::InputFloat3("position", reinterpret_cast<float *>(&camera.position));
        ImGui::SliderFloat("FOV", &camera.fov, 10.0f, 120.0f);
        const char *modes[] = {"LookAt", "TransformInverse"};
        int selected = (camera_view_mode == CameraViewMode::LookAt) ? 0 : 1;
        if (ImGui::Combo("mode", &selected, modes, IM_ARRAYSIZE(modes)))
        {
            camera_view_mode = (selected == 0) ? CameraViewMode::LookAt : CameraViewMode::TransformInverse;
        }

        ImGui::Separator();

        static float dir_dir[3] = {0.3f, -1.0f, -0.4f};
        static bool dir_enabled = true;
        static float dir_color[3] = {1.0f, 1.0f, 1.0f};
        static float dir_intensity = 1.5f;
        ImGui::Text("DIRECTIONAL LIGHT PARAMETERS");
        ImGui::InputFloat3("direction of light", dir_dir);
        ImGui::ColorEdit3("direction light color", dir_color);
        ImGui::SliderFloat("direction light intensity", &dir_intensity, 0.0f, 5.0f);
        ImGui::Checkbox("direction light enabled?", &dir_enabled);

        ImGui::Text("POINT LIGHTS PARAMETERS");
        {
            char *current_memory = static_cast<char *>(point_lights_ssbo->mapped_region);
            int *header = reinterpret_cast<int *>(current_memory);

            ImGui::SliderInt("amount of point lights", &header[0], 0, 8);

            PointLightCPU *pls = reinterpret_cast<PointLightCPU *>(current_memory + 16);

            int n = header[0];
            for (int i = 0; i < n; ++i)
            {
                ImGui::PushID(i);
                ImGui::Text("point light %d", i);
                ImGui::InputFloat3("position", &pls[i].pos_int.x);
                ImGui::SliderFloat("intensity", &pls[i].pos_int.w, 0.0f, 10.0f);
                ImGui::ColorEdit3("color", &pls[i].color_radius.x);
                ImGui::InputFloat("radius", &pls[i].color_radius.w);
                ImGui::InputFloat3("attenuation", &pls[i].atten.x);
                bool enabled = pls[i].atten.w > 0.5f;
                if (ImGui::Checkbox("enabled ?", &enabled))
                    pls[i].atten.w = enabled ? 1.0f : 0.0f;
                ImGui::Separator();
                ImGui::PopID();
            }
        }

        ImGui::Separator();
        ImGui::Text("SPOT LIGHTS PARAMETERS");
        {
            char *current_memory = static_cast<char *>(spot_lights_ssbo->mapped_region);
            int *header = reinterpret_cast<int *>(current_memory);
            ImGui::SliderInt("amount spot lights", &header[0], 0, 4);

            SpotLightCPU *sls = reinterpret_cast<SpotLightCPU *>(current_memory + 16);
            int n = header[0];
            for (int i = 0; i < n; ++i)
            {
                ImGui::PushID(100 + i);
                ImGui::Text("spot light %d", i);
                ImGui::InputFloat3("position", &sls[i].pos_int.x);
                ImGui::ColorEdit3("color", &sls[i].color_outer.x);
                ImGui::SliderFloat("intensity", &sls[i].pos_int.w, 0.0f, 10.0f);
                ImGui::InputFloat3("direction", &sls[i].dir_inner.x);

                float innerDeg = acosf(sls[i].dir_inner.w) * 180.0f / M_PI;
                float outerDeg = acosf(sls[i].color_outer.w) * 180.0f / M_PI;
                if (ImGui::SliderFloat("inner degree", &innerDeg, 0.0f, 90.0f))
                {
                    sls[i].dir_inner.w = cosf(innerDeg * M_PI / 180.0f);
                }
                if (ImGui::SliderFloat("outer degree", &outerDeg, 0.0f, 90.0f))
                {
                    sls[i].color_outer.w = cosf(outerDeg * M_PI / 180.0f);
                }
                ImGui::InputFloat3("attenuation", &sls[i].atten.x);
                bool enabled = sls[i].atten.w > 0.5f;
                if (ImGui::Checkbox("enabled?", &enabled))
                    sls[i].atten.w = enabled ? 1.0f : 0.0f;
                ImGui::Separator();
                ImGui::PopID();
            }
        }

        ImGui::End();

        if (!ImGui::IsWindowHovered())
        {
            using namespace veekay::input;

            float cp = cosf(camera.rotation.x);
            veekay::vec3 forward = {-cp * sinf(camera.rotation.y), sinf(camera.rotation.x), -cp * cosf(camera.rotation.y)};
            veekay::vec3 right = veekay::vec3::normalized(veekay::vec3::cross(forward, camera.up));
            veekay::vec3 up = veekay::vec3::normalized(veekay::vec3::cross(forward, right));

            if (keyboard::isKeyDown(keyboard::Key::w))
            {
                camera.position -= forward * mouse_speed;
            }
            if (keyboard::isKeyDown(keyboard::Key::s))
            {
                camera.position += forward * mouse_speed;
            }
            if (keyboard::isKeyDown(keyboard::Key::d))
            {
                camera.position += right * mouse_speed;
            }
            if (keyboard::isKeyDown(keyboard::Key::a))
            {
                camera.position -= right * mouse_speed;
            }
            if (keyboard::isKeyDown(keyboard::Key::q))
            {
                camera.position += up * mouse_speed;
            }
            if (keyboard::isKeyDown(keyboard::Key::z))
            {
                camera.position -= up * mouse_speed;
            }

            if (mouse::isButtonDown(mouse::Button::left))
            {
                auto md = mouse::cursorDelta();

                camera.rotation.y += float(md.x) * mouse_sens;
                camera.rotation.x += float(-md.y) * mouse_sens;

                const float max_pitch_angle_radians = 1.49f;

                if (camera.rotation.x > max_pitch_angle_radians)
                {
                    camera.rotation.x = max_pitch_angle_radians;
                }
                if (camera.rotation.x < -max_pitch_angle_radians)
                {
                    camera.rotation.x = -max_pitch_angle_radians;
                }
            }
        }

        // aspect ratio for view-projection matrix
        float aspect = float(veekay::app.window_width) / float(veekay::app.window_height);

        // uniform buffer for scene data for shader
        SceneUniforms scene_uniforms{};

        scene_uniforms.view_projection = camera.view_projection(aspect);

        scene_uniforms.camera_position = veekay::vec4{camera.position.x, camera.position.y, camera.position.z, 1.0f};

        scene_uniforms.dir_light_dir = veekay::vec4{veekay::vec3::normalized({dir_dir[0], dir_dir[1], dir_dir[2]}).x,
                                                    veekay::vec3::normalized({dir_dir[0], dir_dir[1], dir_dir[2]}).y,
                                                    veekay::vec3::normalized({dir_dir[0], dir_dir[1], dir_dir[2]}).z,
                                                    dir_enabled ? 1.0f : 0.0f};

        scene_uniforms.dir_light_color = veekay::vec4{dir_color[0], dir_color[1], dir_color[2], dir_intensity};

        scene_uniforms.time = current_time;

        std::vector<ModelUniforms> model_uniforms(models.size());

        // updating uniform-buffers for every object
        for (size_t i = 0, n = models.size(); i < n; ++i)
        {

            const Model &current_model = models[i];

            ModelUniforms uniform_for_model{};

            uniform_for_model.model = current_model.transform.matrix();

            uniform_for_model.albedo_color = veekay::vec4{current_model.albedo_color.x,
                                                          current_model.albedo_color.y,
                                                          current_model.albedo_color.z,
                                                          0.0f};

            uniform_for_model.specular_color = veekay::vec4{current_model.specular_color.x,
                                                            current_model.specular_color.y,
                                                            current_model.specular_color.z,
                                                            0.0f};

            uniform_for_model.misc = veekay::vec4{current_model.shininess,
                                                  current_model.emissive_strength,
                                                  current_model.opacity,
                                                  current_model.specular_scale};

            model_uniforms[i] = uniform_for_model;
        }

        *(SceneUniforms *)scene_uniforms_buffer->mapped_region = scene_uniforms;

        const size_t alignment = veekay::graphics::Buffer::structureAlignment(sizeof(ModelUniforms));

        // coping data from uniforms to GPU
        for (size_t i = 0, n = model_uniforms.size(); i < n; ++i)
        {

            const ModelUniforms &uniforms = model_uniforms[i];

            char *const pointer = static_cast<char *>(model_uniforms_buffer->mapped_region) + i * alignment;

            *reinterpret_cast<ModelUniforms *>(pointer) = uniforms;
        }
    }

    void render(VkCommandBuffer cmd, VkFramebuffer framebuffer)
    {
        vkResetCommandBuffer(cmd, 0);

        { // NOTE: Start recording rendering commands
            VkCommandBufferBeginInfo info{
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            };

            vkBeginCommandBuffer(cmd, &info);
        }

        { // NOTE: Use current swapchain framebuffer and clear it
            VkClearValue clear_color{.color = {{0.1f, 0.1f, 0.1f, 1.0f}}};
            VkClearValue clear_depth{.depthStencil = {1.0f, 0}};

            VkClearValue clear_values[] = {clear_color, clear_depth};

            VkRenderPassBeginInfo info{
                .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                .renderPass = veekay::app.vk_render_pass,
                .framebuffer = framebuffer,
                .renderArea = {
                    .extent = {
                        veekay::app.window_width,
                        veekay::app.window_height},
                },
                .clearValueCount = 2,
                .pClearValues = clear_values,
            };

            vkCmdBeginRenderPass(cmd, &info, VK_SUBPASS_CONTENTS_INLINE);
        }

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        VkDeviceSize zero_offset = 0;

        VkBuffer current_vertex_buffer = VK_NULL_HANDLE;
        VkBuffer current_index_buffer = VK_NULL_HANDLE;

        const size_t model_uniforms_alignment =
            veekay::graphics::Buffer::structureAlignment(sizeof(ModelUniforms));

        for (size_t i = 0, n = models.size(); i < n; ++i)
        {
            const Model &model = models[i];
            const Mesh &mesh = model.mesh;

            if (current_vertex_buffer != mesh.vertex_buffer->buffer)
            {
                current_vertex_buffer = mesh.vertex_buffer->buffer;
                vkCmdBindVertexBuffers(cmd, 0, 1, &current_vertex_buffer, &zero_offset);
            }

            if (current_index_buffer != mesh.index_buffer->buffer)
            {
                current_index_buffer = mesh.index_buffer->buffer;
                vkCmdBindIndexBuffer(cmd, current_index_buffer, zero_offset, VK_INDEX_TYPE_UINT32);
            }

            uint32_t offset = i * model_uniforms_alignment;
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
                                    0, 1, &scene_descriptor_set, 1, &offset);

            // Binding materials for every model by id
            int materialId = model.material_id;

            if (materialId < 0 || materialId >= (int)materials.size())
            {
                materialId = 0;
            }

            VkDescriptorSet matSet = materials[materialId].descriptor_set;
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
                                    1, 1, &matSet, 0, nullptr);

            vkCmdDrawIndexed(cmd, mesh.indices, 1, 0, 0, 0);
        }

        vkCmdEndRenderPass(cmd);
        vkEndCommandBuffer(cmd);
    }

} // namespace

int main()
{
    return veekay::run({
        .init = initialize,
        .shutdown = shutdown,
        .update = update,
        .render = render,
    });
}