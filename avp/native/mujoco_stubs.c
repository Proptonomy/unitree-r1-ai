// The one thing MuJoCo's engine needs from the XML/mesh compiler it was split from (build_mujoco.sh): the file writer behind
// mj_saveModel, which the app never calls. It fails instead of writing.
#include <mujoco/mujoco.h>

mjtSize mju_writeResource(const char* name, const void* buffer, mjtSize nbytes, const mjVFS* vfs, char* error, size_t nerror) {
  if (error && nerror > 0) mju_strncpy(error, "writing files is not built into this library", nerror);
  return -1;
}
