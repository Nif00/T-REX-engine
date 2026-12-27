#pragma once
// Holds generated text to a JSON schema: each candidate token is fed to a copy of the
// matcher, and only tokens that keep the text a possible prefix of a valid value pass.
//
// Understood: type, properties, required, additionalProperties, items, minItems,
// maxItems, enum, const, anyOf, oneOf, $ref into $defs/definitions. Other keywords
// (pattern, minLength, minimum, ...) are not enforced.
#include "chat/chat_format.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace trex::chat {

struct SchemaNode;

class Schema {
public:
    static std::shared_ptr<const Schema> compile(const ojson& schema); // throws RequestError
    ~Schema();
    const SchemaNode* root() const { return root_; }

private:
    std::vector<std::unique_ptr<SchemaNode>> nodes_;
    const SchemaNode* root_ = nullptr;
    friend struct SchemaBuilder;
};

class JsonMatcher {
public:
    struct Frame {
        uint8_t           kind = 0;
        uint8_t           phase = 0;
        uint16_t          spaces = 0;
        int32_t           count = 0;           // array items, or position in a literal
        const SchemaNode* node = nullptr;
        const SchemaNode* child = nullptr;     // node of the object value about to follow
        std::string       text;                // object key so far, or the literal to match
        std::vector<std::string> seen;         // object keys used
    };
    using Stack = std::vector<Frame>;

    explicit JsonMatcher(std::shared_ptr<const Schema> schema);

    // Feeds `bytes`; false (and no change) if no valid value starts this way.
    bool accept(const std::string& bytes);
    bool can_accept(const std::string& bytes) const;
    bool complete() const; // the text so far is a whole value
    bool started() const { return started_; }

private:
    bool step(std::vector<Stack>& states, const std::string& bytes) const;

    std::shared_ptr<const Schema> schema_;
    std::vector<Stack> states_; // one per way the text can still be read
    bool started_ = false;
};

} // namespace trex::chat
