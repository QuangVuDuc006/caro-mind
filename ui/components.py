"""Small reusable Pygame controls."""

from dataclasses import dataclass

import pygame

from . import theme


@dataclass(slots=True)
class Button:
    """A compact mouse-target button with a consistent visual state."""

    rect: pygame.Rect
    label: str
    accent: bool = False
    quiet: bool = False
    enabled: bool = True
    focused: bool = False
    visible: bool = True

    def contains(self, position: tuple[int, int]) -> bool:
        return self.visible and self.enabled and self.rect.collidepoint(position)

    def draw(
        self,
        surface: pygame.Surface,
        font: pygame.font.Font,
        mouse_position: tuple[int, int] | None = None,
    ) -> None:
        if not self.visible:
            return
        hovered = self.contains(mouse_position) if mouse_position is not None else False
        pressed = hovered and pygame.mouse.get_pressed(num_buttons=3)[0]
        if not self.enabled:
            fill = theme.SURFACE_SOFT
            text_color = theme.TEXT_MUTED
        elif self.accent:
            fill = (
                theme.ACCENT_PRESSED
                if pressed
                else theme.ACCENT_HOVER
                if hovered
                else theme.ACCENT
            )
            text_color = theme.ACCENT_TEXT
        elif self.quiet:
            fill = theme.SURFACE_SOFT if hovered else theme.SURFACE
            text_color = theme.TEXT if hovered else theme.TEXT_MUTED
        else:
            fill = theme.SURFACE_RAISED if hovered else theme.SURFACE_SOFT
            text_color = theme.TEXT

        draw_rect = self.rect.move(0, 1) if pressed else self.rect
        pygame.draw.rect(
            surface,
            fill,
            draw_rect,
            border_radius=theme.RADIUS_CONTROL,
        )
        if not self.accent and not self.quiet:
            pygame.draw.rect(
                surface,
                theme.BORDER,
                draw_rect,
                width=1,
                border_radius=theme.RADIUS_CONTROL,
            )
        if self.focused:
            pygame.draw.rect(
                surface,
                theme.ACCENT,
                draw_rect.inflate(4, 4),
                width=2,
                border_radius=theme.RADIUS_CONTROL + 2,
            )
        label = font.render(self.label, True, text_color)
        surface.blit(label, label.get_rect(center=draw_rect.center))


@dataclass(slots=True)
class Selector:
    """A compact labelled value control cycled by the application."""

    rect: pygame.Rect
    label: str
    value: str
    enabled: bool = True
    focused: bool = False
    visible: bool = True

    def contains(self, position: tuple[int, int]) -> bool:
        return self.visible and self.enabled and self.rect.collidepoint(position)

    def draw(
        self,
        surface: pygame.Surface,
        label_font: pygame.font.Font,
        value_font: pygame.font.Font,
        mouse_position: tuple[int, int] | None = None,
    ) -> None:
        if not self.visible:
            return
        hovered = self.contains(mouse_position) if mouse_position is not None else False
        fill = theme.SURFACE_RAISED if hovered and self.enabled else theme.SURFACE_SOFT
        text_color = theme.TEXT if self.enabled else theme.TEXT_MUTED
        pygame.draw.rect(
            surface,
            fill,
            self.rect,
            border_radius=theme.RADIUS_CONTROL,
        )
        pygame.draw.rect(
            surface,
            theme.BORDER,
            self.rect,
            width=1,
            border_radius=theme.RADIUS_CONTROL,
        )
        if self.focused:
            pygame.draw.rect(
                surface,
                theme.ACCENT,
                self.rect.inflate(4, 4),
                width=2,
                border_radius=theme.RADIUS_CONTROL + 2,
            )
        label = label_font.render(self.label, True, theme.TEXT_MUTED)
        value = value_font.render(self.value, True, text_color)
        surface.blit(label, (self.rect.left + 10, self.rect.top + 5))
        surface.blit(value, (self.rect.left + 10, self.rect.top + 19))
        if self.enabled:
            chevron = value_font.render("›", True, theme.TEXT_MUTED)
            surface.blit(
                chevron,
                chevron.get_rect(midright=(self.rect.right - 8, self.rect.centery + 5)),
            )
