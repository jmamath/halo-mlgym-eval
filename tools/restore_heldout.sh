# @yaml
# signature: restore <version>
# docstring: replaces the workspace files (everything except data/) with those of a saved version, so you can build on any earlier version; `validate` prints each version's number
# arguments:
#   version:
#     type: integer
#     description: the number of the saved version to restore
#     required: true
restore() {
    echo "<<RESTORE||"
    echo "$1"
    echo "||RESTORE>>"
}
