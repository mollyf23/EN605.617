//============================================================================
//	Johns Hopkins University Engineering Programs for Professionals
//	605.667 Computer Graphics and 605.767 Applied Computer Graphics
//	Instructor:	Brian Russin
//
//	Author:	  Molly Fawcett
//	File:     terrain_node.hpp
//	Purpose:  Scene graph geometry node indicating a triangle mesh based on a height field.
//
//============================================================================

#ifndef __SCENE_TERRAIN_NODE_HPP__
#define __SCENE_TERRAIN_NODE_HPP__

#include "scene/geometry_node.hpp"

namespace cg
{

  /**
   * Triangle mesh surface. Uses indexed vertex arrays. Stores
   * vertices as VertexAndNormal.
   */
  class TerrainNode : public GeometryNode
  {
  public:
    /**
     * Constructor.
     */
    TerrainNode();

    /**
     * Destructor.
     */
    ~TerrainNode();

    // Build buffers for an N x N grid 
    void init(uint32_t n, int32_t position_loc, int32_t normal_loc);

    // Copy new vertex data into the existing VBO when terrain updates
    void set_vertices(const VertexAndNormal *host_verts);

    /**
     * Draw this geometry node.
     */
    void draw(SceneState &scene_state) override;

    /**
     * Creates vertex buffers for this object.
     */
    void create_vertex_buffers(int32_t position_loc, int32_t normal_loc);

  protected:
    // Vertex buffer support
    GLsizei face_count_;
    GLuint vao_;
    GLuint vbo_;
    GLuint facebuffer_;
    uint32_t n_;

    // Use uint32_t for face list indexes to support large meshes with more than 65536 vertices.
    std::vector<uint32_t> faces_;

    /**
     * Form triangle face indexes for a surface constructed using a double loop -
     * one can be considered rows of the surface and the other can be considered
     * columns of the surface. Assumes the vertex list is populated in "row"
     * order.
     * @param  num_rows  Number of rows
     * @param  num_cols  Number of columns
     */
    void construct_row_col_face_list(uint32_t num_rows, uint32_t num_cols);

    // Convenience method to get the index into the vertex list given the
    // "row" and "column" of the subdivision/grid
    uint32_t get_index(uint32_t row, uint32_t col, uint32_t num_cols) const;
  };

} // namespace cg

#endif
