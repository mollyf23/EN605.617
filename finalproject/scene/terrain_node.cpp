#include "scene/terrain_node.hpp"

namespace cg
{

    TerrainNode::TerrainNode() : GeometryNode(), face_count_{0}, vao_{0}, vbo_{0}, facebuffer_{0}, n_{0} {}

    TerrainNode::~TerrainNode()
    {
        // Delete vertex buffer objects
        glDeleteBuffers(1, &vbo_);
        glDeleteBuffers(1, &facebuffer_);
        glDeleteVertexArrays(1, &vao_);
    }

    void TerrainNode::draw(SceneState &scene_state)
    {
        glBindVertexArray(vao_);
        glDrawElements(GL_TRIANGLES, face_count_, GL_UNSIGNED_INT, (void *)0);
        glBindVertexArray(0);
    }

    void TerrainNode::create_vertex_buffers(int32_t position_loc, int32_t normal_loc)
    {
        // Delete any existing vertex buffer objects and vertex array object
        glDeleteBuffers(1, &vbo_);
        glDeleteBuffers(1, &facebuffer_);
        glDeleteVertexArrays(1, &vao_);

        // Generate vertex buffers for the vertex list and the face list
        glGenBuffers(1, &vbo_);
        glGenBuffers(1, &facebuffer_);

        // Bind the vertex list to the vertex buffer object
        glBindBuffer(GL_ARRAY_BUFFER, vbo_);
        glBufferData(GL_ARRAY_BUFFER,
                     n_ * n_ * sizeof(VertexAndNormal),
                     nullptr,
                     GL_DYNAMIC_DRAW);

        // Bind the face list to the vertex buffer object
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, facebuffer_);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER,
                     faces_.size() * sizeof(uint32_t),
                     (void *)&faces_[0],
                     GL_STATIC_DRAW);

        // Copy the face list count for use in Draw
        face_count_ = static_cast<GLsizei>(faces_.size());

        // clear faces_ now that it is in the VBO
        faces_.clear();
        faces_.shrink_to_fit();

        // Allocate a VAO, enable it and set the vertex attribute arrays and pointers
        glGenVertexArrays(1, &vao_);
        glBindVertexArray(vao_);

        // Bind the vertex buffer, set the vertex position attribute and the vertex normal attribute
        glBindBuffer(GL_ARRAY_BUFFER, vbo_);
        glVertexAttribPointer(position_loc, 3, GL_FLOAT, GL_FALSE, sizeof(VertexAndNormal), (void *)0);
        glVertexAttribPointer(
            normal_loc, 3, GL_FLOAT, GL_FALSE, sizeof(VertexAndNormal), (void *)(sizeof(Point3)));
        glEnableVertexAttribArray(position_loc);
        glEnableVertexAttribArray(normal_loc);

        // Bind the face list buffer and draw.
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, facebuffer_);

        // Make sure changes to this VAO are local
        glBindVertexArray(0);
    }

    void TerrainNode::construct_row_col_face_list(uint32_t num_rows, uint32_t num_cols)
    {

        for (uint32_t row = 0; row < num_rows - 1; row++)
        {
            for (uint32_t col = 0; col < num_cols - 1; col++)
            {
                // Divide each square into 2 triangles - make sure they are ccw.
                // GL_TRIANGLES draws independent triangles for each set of 3 vertices
                faces_.push_back(get_index(row + 1, col, num_cols));
                faces_.push_back(get_index(row, col, num_cols));
                faces_.push_back(get_index(row, col + 1, num_cols));

                faces_.push_back(get_index(row + 1, col, num_cols));
                faces_.push_back(get_index(row, col + 1, num_cols));
                faces_.push_back(get_index(row + 1, col + 1, num_cols));
            }
        }
    }

    void TerrainNode::init(uint32_t n, int32_t position_loc, int32_t normal_loc)
    {
        n_ = n;
        faces_.clear();
        construct_row_col_face_list(n_, n_);
        create_vertex_buffers(position_loc, normal_loc);
    }

    // Copy new vertex data into the existing VBO when terrain updates
    void TerrainNode::set_vertices(const VertexAndNormal *host_verts)
    {
        glBindBuffer(GL_ARRAY_BUFFER, vbo_);
        glBufferSubData(GL_ARRAY_BUFFER, 0, n_ * n_ * sizeof(VertexAndNormal), host_verts);
        glBindBuffer(GL_ARRAY_BUFFER, 0);
    }

    uint32_t TerrainNode::get_index(uint32_t row, uint32_t col, uint32_t num_cols) const
    {

        return static_cast<uint32_t>((row * num_cols) + col);
    }

} // namespace cg
